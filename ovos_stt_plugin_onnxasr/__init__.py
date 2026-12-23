import os
import time
from collections import OrderedDict
from contextlib import contextmanager
from os.path import join
from threading import Lock, RLock
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import onnx_asr
except ModuleNotFoundError as e:
    if e.name != "onnxruntime":
        raise
    raise ImportError(
        "onnxruntime is not installed. Install the plugin with the [cpu] extra, "
        "or with the [gpu] extra for onnxruntime-gpu."
    ) from e

from ovos_plugin_manager.templates.stt import STT
from ovos_spec_tools.language import standardize_lang
from ovos_plugin_manager.utils.audio import AudioData

from ovos_utils.log import LOG
from ovos_utils.xdg_utils import xdg_data_home

from ovos_stt_plugin_onnxasr._compat import ensure_model_types
from ovos_stt_plugin_onnxasr.defaults import (DEFAULT_CPU_MODEL, DEFAULT_MODEL,
                                              LANG_DEFAULTS, cpu_friendly_only,
                                              env_lang_defaults, is_cpu_friendly,
                                              quantization_for, resolve_model)


# A model that failed to load is tried again after this many seconds.
FAILED_MODEL_RETRY_SECONDS = 60


class OnnxASR(STT):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Register the model types the plugin carries with onnx-asr.
        ensure_model_types()
        # Restricts model selection to models a CPU-only deployment can
        # actually run. Off by default, so an unset config keeps today's
        # behaviour: every model in the catalogue stays selectable.
        self.cpu_models_only = self._parse_bool(
            self.config.get("cpu_models_only"), "cpu_models_only")
        # ``model`` names one model for every language. It is the operator's
        # own choice, so it wins over the built-in registry: a configured model
        # is what the plugin serves. The registry picks per language for an
        # operator who names no model.
        self.configured_model_id = self.config.get("model") or None
        if self.cpu_models_only and self.configured_model_id \
                and not is_cpu_friendly(self.configured_model_id):
            raise ValueError(
                f"'model' is set to '{self.configured_model_id}', which "
                f"'cpu_models_only' excludes as unsuitable for CPU-only "
                f"inference; pick a smaller model or unset 'cpu_models_only'")
        self.default_model_id = self.configured_model_id or (
            DEFAULT_CPU_MODEL if self.cpu_models_only else DEFAULT_MODEL)
        # Optional per-language routing: {"lang2model": {"ru": "gigaam-v2-rnnt", ...}}.
        # Keys are BCP-47 tags (full tags like "pt-br" or primary subtags like
        # "pt"; full tags win). A language named here, or by an
        # ONNX_ASR_DEFAULT_<LANG> env var, beats ``model`` as well: it is the
        # more specific instruction. A language nobody named falls to the
        # built-in best-model-per-language registry (defaults.LANG_DEFAULTS).
        # Models load lazily on first request for their language and stay
        # cached, so one server instance can serve every language.
        self.lang2model = dict(self.config.get("lang2model") or {})
        if self.cpu_models_only:
            for lang, model_id in self.lang2model.items():
                if not is_cpu_friendly(model_id):
                    raise ValueError(
                        f"lang2model['{lang}'] is set to '{model_id}', which "
                        f"'cpu_models_only' excludes as unsuitable for "
                        f"CPU-only inference; pick a smaller model or unset "
                        f"'cpu_models_only'")
        # The per-language registry a request actually resolves against.
        # Filtered to models a CPU-only deployment can run, when the flag
        # asks for that; unfiltered otherwise, so the default list is exactly
        # `defaults.LANG_DEFAULTS`.
        self._lang_registry = (cpu_friendly_only(LANG_DEFAULTS)
                               if self.cpu_models_only else LANG_DEFAULTS)
        self._models = OrderedDict()
        # Model ids that failed to load. Kept so a broken or unreachable model
        # is not retried on every request for its language.
        self._failed_models = {}  # model id -> time.monotonic() of the failure
        # Caps how many onnx-asr models stay resident at once. Each model is
        # multi-GB, and one gets loaded per language actually requested, so
        # an unbounded cache on a multi-language deployment grows without
        # limit. Unset (the default) keeps every model loaded forever.
        # When set, the least-recently-used model is evicted the moment a new
        # one would exceed the cap. This bounds what the cache retains, not
        # peak memory: a model being transcribed through is held by the thread
        # using it, so eviction cannot reach it.
        self.max_loaded_models = self._parse_max_loaded_models(
            self.config.get("max_loaded_models"))
        # Pads each request's audio with silence up to the next multiple of
        # this many seconds, so that most requests reach the model with the
        # same length. On the CUDA execution provider a request whose audio is
        # not as long as the one before pays for the convolutions being set up
        # again: measured on a Tesla P40 with nemo-parakeet-tdt-0.6b-v3, 559 ms
        # a request against 186 ms once every request was padded to 4 seconds.
        # The silence can change what a model writes ("ten" became "10"), so
        # it is unset by default and the audio is passed on as it arrived.
        self.pad_to_seconds = self._parse_pad_to_seconds(
            self.config.get("pad_to_seconds"))
        # Same goal as pad_to_seconds, without the silence reaching the model:
        # the waveform is padded to the next multiple of this many seconds and
        # the true length is still handed to the model, the way a batch of
        # unequal clips is, so the encoder masks the padding. Measured on the
        # RTX 4060 and nemo-parakeet-tdt-0.6b-v3: the same words in 160 of 160
        # requests, 119 ms a request against 27 ms. Unset by default.
        self.mask_pad_to_seconds = self._parse_pad_to_seconds(
            self.config.get("mask_pad_to_seconds"), "mask_pad_to_seconds")
        # The server answers requests from a threadpool; the cache is mutated
        # from every one of those threads.
        self._lock = RLock()
        # one load at a time: a second first request for a model waits for
        # the first load instead of racing it on the same download directory
        self._load_lock = Lock()
        self._load_startup_model()

    def _load_startup_model(self):
        """
        Load the model that the first request in ``self.lang`` gets.

        Loading the default model instead would hold two models in memory from
        that request on, wherever the language has a model of its own (on a
        2 GB device, ~300 MB for nothing).

        When that model cannot be loaded, the default one is, as for a request
        (see ``_load_with_fallback``). A default model that cannot be loaded
        raises its own error, so misconfiguration fails at startup.
        """
        model_id = self._resolve(self.lang)
        try:
            self.get_model(model_id)
        except Exception as err:
            if model_id == self.default_model_id:
                raise
            self._failed_models[model_id] = time.monotonic()
            LOG.error(f"failed to load onnx-asr model '{model_id}' for "
                      f"language '{self.lang}' at startup: {err}; loading "
                      f"'{self.default_model_id}'")
            self.get_model(self.default_model_id)

    def _resolve(self, tag: str) -> str:
        """The id of the model that serves ``tag``."""
        return resolve_model(tag, self.lang2model, self.default_model_id,
                             configured_model=self.configured_model_id,
                             registry=self._lang_registry)

    @staticmethod
    def _parse_max_loaded_models(value) -> Optional[int]:
        """
        Normalize the ``max_loaded_models`` config value to a positive int.

        Configuration reaches plugins from hand-edited files and from
        environment injection, so a value can arrive as a string. A value that
        cannot bound a cache -- unparseable, or below 1 -- is reported and
        treated as unset, because refusing to start would take down a server
        over a tuning knob.
        """
        if value is None:
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            LOG.error(f"ignoring invalid max_loaded_models: {value!r}")
            return None
        if parsed < 1:
            LOG.error(f"ignoring max_loaded_models={parsed}, it must be at "
                      f"least 1; the cache is unbounded")
            return None
        return parsed

    @staticmethod
    def _parse_pad_to_seconds(value, name: str = "pad_to_seconds") -> Optional[float]:
        """
        Normalize the ``pad_to_seconds`` (or ``name``) config value to a
        positive float.

        Configuration reaches plugins from hand-edited files and from
        environment injection, so a value can arrive as a string. A value that
        names no length -- unparseable, zero or negative -- is reported and
        treated as unset, because refusing to start would take down a server
        over a tuning knob.
        """
        if value is None:
            return None
        try:
            # a bool is a number to float(), and names no length
            parsed = None if isinstance(value, bool) else float(value)
        except (TypeError, ValueError):
            parsed = None
        if parsed is None:
            LOG.error(f"ignoring invalid {name}: {value!r}")
            return None
        if not parsed > 0 or parsed == float("inf"):
            LOG.error(f"ignoring {name}={value!r}, it must be a "
                      f"positive number of seconds; audio is not padded")
            return None
        return parsed

    @staticmethod
    def _model_sample_rate(model) -> int:
        """
        The sample rate onnx-asr resamples to for ``model``: its ASR backend's
        ``_get_sample_rate()``, 16000 when the backend does not say (older
        onnx-asr, a test double).
        """
        try:
            return int(model.asr._get_sample_rate())
        except (AttributeError, TypeError, ValueError):
            return 16000

    def _mask_padded(self, model) -> None:
        """
        Make ``model`` pad every waveform it is given to the next multiple of
        ``mask_pad_to_seconds`` while passing the true lengths on, so the
        padding is masked rather than heard. Done once per loaded model: the
        onnx-asr adapter calls ``_recognize_batch(waveforms, lengths)`` for
        every request, after resampling to the model's own rate (16 kHz for
        most models, 8 kHz for T-One), so the step counts samples at that
        rate and the pad is ``mask_pad_to_seconds`` of audio whatever the
        model.
        """
        step = round(self.mask_pad_to_seconds * self._model_sample_rate(model))
        if step < 1 or getattr(model, "_ovos_mask_pad_step", None) == step:
            return
        original = getattr(model, "_recognize_batch", None)
        if original is None:
            LOG.warning("mask_pad_to_seconds: this onnx-asr version has no "
                        "batch entry point to pad; audio is passed as it is")
            return

        def padded(waveforms, waveforms_len, /, **kwargs):
            missing = -waveforms.shape[1] % step
            if missing:
                waveforms = np.pad(waveforms, ((0, 0), (0, missing)))
            return original(waveforms, waveforms_len, **kwargs)

        model._recognize_batch = padded
        model._ovos_mask_pad_step = step

    def _padded(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        ``waveform`` with silence appended up to the next multiple of
        ``pad_to_seconds``; unchanged when it already is one.
        """
        step = round(self.pad_to_seconds * sample_rate)
        if step < 1:
            return waveform
        missing = -len(waveform) % step
        if not missing:
            return waveform
        return np.concatenate(
            [waveform, np.zeros(missing, dtype=waveform.dtype)])

    @staticmethod
    def _parse_bool(value, name: str) -> bool:
        """
        Normalize the config value of ``name`` to a bool.

        Configuration reaches plugins from hand-edited files and from
        environment injection, so a value can arrive as a string, or as
        garbage. A value this cannot read as a bool is reported and treated
        as unset (off), because refusing to start would take down a server
        over a tuning knob.
        """
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off", ""):
                return False
        LOG.error(f"ignoring invalid {name}: {value!r}")
        return False

    def get_model(self, model_id: str):
        """
        Load (or fetch from cache) the onnx-asr model for ``model_id``.

        Returns:
            tuple: (model, accepts_language, accepts_target_language,
                languages) where ``languages`` names the language hints a
                Whisper vocabulary can select, or None for other families.

        The server answers requests from a threadpool, so the cache is guarded
        by a lock and the loaded entry is returned directly. Reading it back
        out of the cache would race with another thread evicting it.
        Loads are serialized, so concurrent first requests load a model once.
        """
        with self._lock:
            if model_id in self._models:
                self._models.move_to_end(model_id)
                return self._models[model_id]
        with self._load_lock:
            return self._load_entry(model_id)

    def _load_entry(self, model_id: str):
        """Load ``model_id`` into the cache. Call with ``_load_lock`` held."""
        with self._lock:
            if model_id in self._models:  # another thread loaded it while we waited
                self._models.move_to_end(model_id)
                return self._models[model_id]
            # Evict down to one free slot BEFORE loading. Loading first would
            # put cap + 1 models in memory at the moment memory is tightest,
            # which is the OOM this cap exists to prevent.
            self._evict_lru(headroom=1)

        # A model this plugin picked from the registry must not be lost because
        # its repository holds no quantized weights.
        requested = self.config.get("quantization")
        quantization = quantization_for(model_id, requested)
        if quantization != requested:
            LOG.info(f"'{model_id}' has no {requested} weights; loading fp32")
        providers = self._get_providers()
        if providers:
            LOG.info(f"onnx-asr using providers: {providers}")
        LOG.info(f"loading onnx-asr model: {model_id}")
        model = self._load(model_id, quantization, providers)
        # onnx-asr accepts a `language` hint only for Whisper and Canary
        # models, and `target_language` only for Canary. Passing them to
        # other architectures is outside the RecognizeOptions contract,
        # so gate them on the loaded model family.
        # SpeechLlm and Wav2Vec2Adapters are vendored families (see _shims).
        asr_name = type(model.asr).__name__
        accepts_language = "Whisper" in asr_name or asr_name in ("NemoConformerAED", "SpeechLlm", "Wav2Vec2Adapters")
        accepts_target_language = asr_name == "NemoConformerAED"
        # A Whisper decoder selects the language through a "<|xx|>" token in
        # its vocabulary, so a fine-tune into a language Whisper never carried
        # has no token to select. onnx-asr looks the token up unguarded, which
        # raises KeyError on the Setswana, Sesotho, Fongbe, Tigre, Umbundu
        # and Vai exports and answers the request with a 500. Those exports
        # are monolingual, so the languages the vocabulary does list are
        # collected here and the hint is dropped for anything else.
        languages = None
        if "Whisper" in asr_name:
            languages = {token[2:-2] for token in model.asr._tokens
                         if token.startswith("<|") and token.endswith("|>")}
        entry = (model, accepts_language, accepts_target_language, languages)

        with self._lock:
            self._models[model_id] = entry
            self._models.move_to_end(model_id)
            self._evict_lru()
        return entry

    def _model_dir(self, model_id: str) -> str:
        """
        Directory to hold ``model_id``'s files, one plain directory per model.

        onnx-asr passes this to ``snapshot_download`` as ``local_dir``, which
        writes real files. Without it the download lands in the shared
        Hugging Face cache, where every file is a blob under ``blobs/`` and
        the snapshot directory holds symlinks to them.

        That layout does not load. A model whose weights sit in an external
        ``.onnx_data`` file names it as a sibling, and onnxruntime 1.30
        resolves the symlinked model to its blob before looking for that
        sibling, so the sibling lands outside the model's directory and
        validation refuses it:

            External data path validation failed for initializer:
            decoder.prediction.embed.weight. Error: External data path
            escapes model directory.

        Many of the models that this plugin's registry names ship ``.onnx_data``,
        so this is most of the nemo and whisper-small fleet rather than one
        model. Measured in T-4461.

        ``model_dir`` in the plugin config names the root; the default sits
        under the XDG data directory. The model id becomes one path segment,
        so ``OpenVoiceOS/x`` and a bare ``x`` cannot collide.
        """
        root = self.config.get("model_dir") or join(
            xdg_data_home(), "ovos_stt_plugin_onnxasr")
        return join(root, model_id.replace("/", "--"))

    def _session_options(self):
        """
        onnxruntime session options from the config, or None for its defaults.

        ``low_memory: true`` is for devices with little memory (a Mycroft
        Mark II or a Raspberry Pi with 2 GB). onnxruntime then does not keep
        a second, prepacked copy of the weights, and does not hold on to the
        memory of its largest run in an arena.
        """
        if not self._parse_bool(self.config.get("low_memory"), "low_memory"):
            return None
        import onnxruntime as rt
        options = rt.SessionOptions()
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.disable_prepacking", "1")
        return options

    def _load(self, model_id: str, quantization: Optional[str],
              providers: Optional[List[str]]):
        """
        Load ``model_id`` from its directory, and finish a download that was
        cut short.

        onnx-asr downloads only into a directory that does not exist yet. Once
        the directory exists it loads from it and never asks the network
        again. A download that was interrupted therefore fails on every start,
        until someone removes the directory by hand.

        When a load fails and the download's own bookkeeping shows files that
        it started and did not finish, exactly those files are downloaded, and
        the model is loaded once more. No file that is in the directory is
        removed, replaced or downloaded again. If the files cannot be fetched,
        or if another process is downloading into the directory, the first
        error is raised, as it was without this.

        A directory that holds the fp32 files and not those of
        ``quantization`` loads fp32, with a warning. That is what a device has
        when the quantized weights of a model came after its first download.

        A process that downloads into the directory, for the first time or to
        finish, holds ``<directory>.lock`` while it does. The lock is only
        ever tried: nobody waits for it. A process that finds it held does
        not download; it fails at once.
        """
        directory = self._model_dir(model_id)

        sess_options = self._session_options()

        def load(weights=quantization):
            return onnx_asr.load_model(model_id,
                                       path=directory,
                                       quantization=weights,
                                       providers=providers,
                                       sess_options=sess_options)

        def load_fp32_instead(error):
            """Load the fp32 files, or raise ``error`` when it is not about
            missing quantized files or when fp32 does not load either."""
            if not quantization or not isinstance(error, FileNotFoundError):
                raise error
            # before the load: the kernel may kill a process that has no room
            # for fp32, and the log must then say why
            LOG.warning(f"'{directory}' does not hold the {quantization} files "
                        f"of '{model_id}' ({error}); loading its fp32 files, "
                        f"which need more memory. Remove the directory to "
                        f"download {quantization}")
            try:
                return load(None)
            except Exception as failure:
                raise error from failure

        if not os.path.isdir(directory):
            # onnx-asr downloads it now. The lock tells a server that starts in
            # the meantime that this download is alive: without it, the files
            # this download has started look like the rest of a dead one.
            with self._download_lock(directory) as alone:
                if alone is False:
                    # the directory is about to appear: a second download into it
                    # would remove what the first one has just written
                    raise RuntimeError(f"another process is downloading "
                                       f"'{model_id}' into '{directory}'")
                return load()  # also without a lock, as it always did
        try:
            return load()
        except Exception as error:
            unfinished = self._unfinished_files(directory)
            if not unfinished:
                return load_fp32_instead(error)
            LOG.warning(f"'{directory}' could not be loaded ({error}); its "
                        f"download stopped before {unfinished}, fetching them")
            try:
                with self._download_lock(directory) as alone:
                    if not alone:
                        raise RuntimeError(f"another process is downloading into "
                                           f"'{directory}', or its lock cannot be taken")
                    self._resume_download(model_id, directory, unfinished)
            except Exception as failure:
                LOG.error(f"the download of '{model_id}' could not be "
                          f"finished: {failure}")
                raise error from failure
        try:
            return load()
        except Exception as error:
            return load_fp32_instead(error)

    @staticmethod
    @contextmanager
    def _download_lock(directory: str):
        """
        Try to be the one process that downloads into ``directory``. True when
        this process holds ``<directory>.lock``; False when another one holds
        it; None when there is no lock to hold (no ``filelock``, a volume that
        cannot be written, a filesystem without such locks). It never waits.
        """
        lock, alone = None, None
        try:
            from filelock import FileLock, Timeout
        except ImportError as error:
            LOG.debug(f"no download lock for '{directory}': {error!r}")
        else:
            try:
                os.makedirs(os.path.dirname(directory), exist_ok=True)
                lock = FileLock(directory + ".lock", timeout=0)
                lock.acquire()
                alone = True
            except Timeout:
                lock, alone = None, False
            except (OSError, NotImplementedError) as error:
                LOG.debug(f"no download lock for '{directory}': {error!r}")
                lock = None
        try:
            yield alone
        finally:
            if lock is not None:
                lock.release()

    @staticmethod
    def _unfinished_files(directory: str) -> List[str]:
        """
        The files that a download into ``directory`` started and did not
        finish, as paths relative to it with ``/`` between the parts.

        The Hugging Face client keeps its bookkeeping in
        ``.cache/huggingface/download``: ``<file>.lock`` from the moment it
        starts a file, ``<file>.metadata`` once the file is whole. A file that
        is in the directory is never named here, whatever the bookkeeping
        says. (The ``*.incomplete`` parts are no sign: the client leaves them
        behind when it downloads a file again.)

        Empty for a directory that somebody filled by hand, and where the
        client removes its lock files (Windows): nothing is resumed there.
        """
        started = join(directory, ".cache", "huggingface", "download")
        unfinished = []
        for folder, _, names in os.walk(started):
            for name in names:
                if not name.endswith(".lock"):
                    continue
                path = os.path.relpath(join(folder, name[:-len(".lock")]), started)
                if name[:-len(".lock")] + ".metadata" not in names \
                        and not os.path.lexists(join(directory, path)):
                    unfinished.append(path.replace(os.sep, "/"))
        return sorted(unfinished)

    @staticmethod
    def _downloaded_revision(directory: str) -> Optional[str]:
        """
        The commit of the model repository that the files in ``directory``
        were downloaded from: the first line of each ``<file>.metadata``.

        None when no file was finished, so there is nothing to agree with.
        ``LookupError`` when the files do not come from one commit: a file
        added to them could then belong to none of them.
        """
        started = join(directory, ".cache", "huggingface", "download")
        commits = set()
        for folder, _, names in os.walk(started):
            for name in names:
                if name.endswith(".metadata"):
                    with open(join(folder, name), encoding="utf-8") as record:
                        commits.add(record.readline().strip())
        if not commits:
            return None
        commit = commits.pop()
        if commits or len(commit) != 40 or not set(commit) <= set("0123456789abcdef"):
            raise LookupError(f"the files in '{directory}' do not name one "
                              f"commit of their repository")
        return commit

    def _resume_download(self, model_id: str, directory: str, files: List[str]):
        """
        Download ``files`` into ``directory``, all from one commit of the
        model repository: that of the files that are there, or else the newest
        one, asked once.

        The caller holds the download lock. The client's own lock of each
        file is tried as well, against a download by something that does not
        take the plugin's lock: the client decides whether to download a file
        before it locks it, so a second downloader removes what the first has
        just finished and fetches it again.
        """
        # here and not at the top: only a repair needs them, and the plugin
        # must load a complete model where none of them is installed
        from filelock import FileLock, Timeout
        from huggingface_hub import HfApi, hf_hub_download
        from onnx_asr.loader import create_asr_resolver

        # a name with a slash is the repository, as it is for onnx-asr. Its
        # resolver is not asked then: it reads config.json, which may be one of
        # the files to fetch.
        repository = model_id if "/" in model_id \
            else create_asr_resolver(model_id, directory).repo_id
        if not repository:
            raise LookupError(f"'{model_id}' names no repository to download from")
        revision = self._downloaded_revision(directory)
        if revision is None:
            # the client writes a file's metadata after the file: a file with no
            # record may come from a commit that is not the newest any more
            if any(name != ".cache" for name in os.listdir(directory)):
                raise LookupError(f"'{directory}' holds files and no record of "
                                  f"the commit they came from")
            revision = HfApi().model_info(repository).sha
        started = join(directory, ".cache", "huggingface", "download")
        try:
            for name in files:
                with FileLock(join(started, *name.split("/")) + ".lock", timeout=0):
                    pass
        except Timeout as held:
            raise RuntimeError(f"another process is downloading into "
                               f"'{directory}'") from held
        for name in files:
            if not os.path.lexists(join(directory, *name.split("/"))):  # still not there
                hf_hub_download(repository, name, revision=revision, local_dir=directory)

    def _evict_lru(self, headroom: int = 0):
        """
        Drop least-recently-used models until the cache holds at most
        ``max_loaded_models - headroom``. No-op when the cap is unset.

        Call with the lock held.
        """
        if not self.max_loaded_models:
            return
        limit = max(self.max_loaded_models - headroom, 0)
        while len(self._models) > limit:
            evicted_id, _ = self._models.popitem(last=False)
            LOG.info(f"evicting onnx-asr model (max_loaded_models={self.max_loaded_models}): {evicted_id}")

    def _load_with_fallback(self, model_id: str, tag: str):
        """
        Load ``model_id``, falling back to the configured default model when
        it cannot be loaded.

        A per-language model can be unavailable for reasons that have nothing
        to do with the request: the download failed, the id is wrong, the host
        is offline. Refusing the request in that case loses a language the
        server can still serve, so an unavailable model degrades to the
        default one instead. The substitution is logged at warning level, so
        it is visible rather than silent.

        A failing model is not retried for ``FAILED_MODEL_RETRY_SECONDS``,
        otherwise every request for that language pays the failure again. After
        that time the next request tries it again, so a transient error does
        not lose the model until the process restarts. The default model itself
        has nothing to fall back to, so its failure is raised.
        """
        candidates = [model_id]
        if self.default_model_id not in candidates:
            candidates.append(self.default_model_id)

        for candidate in candidates:
            failed_at = self._failed_models.get(candidate)
            if failed_at is not None and \
                    time.monotonic() - failed_at < FAILED_MODEL_RETRY_SECONDS:
                continue
            try:
                model = self.get_model(candidate)
            except Exception as err:
                self._failed_models[candidate] = time.monotonic()
                LOG.error(f"failed to load onnx-asr model '{candidate}' "
                          f"for language '{tag}': {err}")
                continue
            self._failed_models.pop(candidate, None)
            if candidate != model_id:
                LOG.warning(f"onnx-asr model '{model_id}' is unavailable, "
                            f"serving language '{tag}' with '{candidate}'")
            return model

        raise RuntimeError(
            f"no usable onnx-asr model for language '{tag}': "
            f"tried {candidates}"
        )

    def _get_providers(self) -> Optional[List[Union[str, Tuple[str, Dict[str, str]]]]]:
        """
        Resolve the onnxruntime execution providers from plugin config.

        ``providers`` (an explicit list of onnxruntime provider names) takes
        precedence; otherwise ``use_cuda: true`` selects CUDA with a CPU
        fallback. When neither is set, returns None so onnx-asr/onnxruntime
        pick their default (CPU).

        ``provider_options`` maps a provider name to the options onnxruntime
        takes for it, e.g. ``{"CUDAExecutionProvider":
        {"cudnn_conv_algo_search": "HEURISTIC"}}``. A provider that has options is
        returned as a ``(name, options)`` pair, the form onnxruntime accepts;
        an entry of ``providers`` may also be written as ``[name, options]``,
        which is how a JSON file spells a pair. Without options the list is
        the plain names, as before.

        GPU execution requires ``onnxruntime-gpu`` installed in place of the
        default ``onnxruntime`` (plus a matching CUDA/cuDNN runtime).

        Returns:
            list | None: Ordered provider list, or None for the default.
        """
        providers = self.config.get("providers")
        if providers:
            providers = list(providers)
        elif self.config.get("use_cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            if self.config.get("provider_options"):
                LOG.warning("ignoring provider_options: they apply to the "
                            "providers that 'providers' or 'use_cuda' select, "
                            "and neither is set")
            return None
        return self._with_provider_options(providers)

    def _with_provider_options(self, providers: list) -> list:
        """
        ``providers`` with the options of ``provider_options`` (and of the
        entries written as ``[name, options]``) attached to each provider.

        Options reach onnxruntime as strings; a bool is written ``"1"`` or
        ``"0"``, which every boolean option of the CUDA provider reads.
        """
        configured = self.config.get("provider_options") or {}
        if not isinstance(configured, dict):
            LOG.error(f"ignoring invalid provider_options: {configured!r}, "
                      f"it must map a provider name to its options")
            configured = {}
        resolved = []
        for entry in providers:
            if isinstance(entry, (list, tuple)):
                name = entry[0]
                own = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
            else:
                name, own = entry, {}
            shared = configured.get(name) or {}
            if not isinstance(shared, dict):
                LOG.error(f"ignoring invalid provider_options of {name}: "
                          f"{shared!r}, it must map an option to its value")
                shared = {}
            options = {**shared, **own}
            if not options:
                resolved.append(name)
                continue
            options = {str(key): ("1" if value is True else "0" if value is False else str(value))
                       for key, value in options.items()}
            resolved.append((name, options))
        return resolved

    @property
    def available_languages(self) -> set:
        # Canonical BCP-47, so a caller comparing against this set is not
        # comparing against however the operator happened to spell a key.
        return {standardize_lang(t) for t in
                set(self._lang_registry) | set(env_lang_defaults()) | set(self.lang2model)}

    def execute(self, audio: AudioData, language: Optional[str] = None):
        """
        Transcribes the provided audio using the configured model and language.

        Parameters:
            audio (AudioData): Audio input to be processed.
            language (Optional[str]): Language code to use for transcription; if omitted, the instance's current language is used.

        Returns:
            transcription (str): Final recognized text for the processed audio.
        """
        tag = standardize_lang(language or self.lang)
        model_id = self._resolve(tag)
        # onnx-asr models use bare ISO 639-1 codes ("en"); OVOS hands us full
        # BCP-47 tags ("en-US"), which raise KeyError inside the decoders. The
        # tag is standardized above, so the subtag is separated by a hyphen
        # whatever the caller wrote.
        lang = tag.split("-")[0]
        model, accepts_language, accepts_target_language, languages = \
            self._load_with_fallback(model_id, tag)
        kwargs = {}
        if accepts_language and (languages is None or lang in languages):
            kwargs["language"] = lang
        elif accepts_language:
            # Without the hint onnx-asr runs Whisper's language detection
            # pass, and a monolingual fine-tune answers in the one language
            # it was trained on.
            LOG.debug(f"'{model_id}' has no '{lang}' token; detecting instead")
        if accepts_target_language:
            kwargs["target_language"] = lang
        waveform = audio.get_np_float32()
        if self.mask_pad_to_seconds:
            self._mask_padded(model)
        if self.pad_to_seconds:
            waveform = self._padded(waveform, audio.sample_rate)
        text = model.recognize(
            waveform,
            sample_rate=audio.sample_rate,
            **kwargs
        )
        return text
