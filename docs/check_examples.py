#!/usr/bin/env python3
"""Compare the README and docs/ with the source files, read as text or AST.

``python3 docs/check_examples.py`` exits 1 on a difference.
``python3 docs/check_examples.py --print-languages`` prints the table of
docs/languages.md.
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_stt_plugin_onnxasr"
LEADERS = ["pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE", "nl-NL",
           "da-DK", "kab", "hi-IN", "bn-IN", "mwr"]
errors = []


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def check(condition, message):
    if not condition:
        errors.append(message)


def constants(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name):
                try:
                    out[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    if isinstance(node.value, ast.Call) and node.value.args \
                            and target.id == "FP32_ONLY_MODELS":
                        out[target.id] = ast.literal_eval(node.value.args[0])
    return out


def split_words(call):
    """The words of ``"a b c".split()``."""
    return ast.literal_eval(call.func.value).split()


def registry(tree, const):
    """Evaluate the statements of defaults.py that fill LANG_DEFAULTS."""
    table = {}

    def value(node, loop_value):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return const[node.id]
        return "".join(part.value if isinstance(part, ast.Constant) else loop_value
                       for part in node.values)

    for node in tree.body:
        if isinstance(node, ast.For):
            for word in split_words(node.iter):
                table[word] = value(node.body[0].value, word)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                and ast.unparse(node.value.func) == "LANG_DEFAULTS.update":
            table.update(ast.literal_eval(node.value.args[0]))
    check(const.get("KNOWN_BAD_MODELS") == {},
          "KNOWN_BAD_MODELS is not empty: this script must drop its models")
    return table


def language_rows(table, const):
    size = re.compile(r"(?:^|[-_])(\d+(?:\.\d+)?)b(?:[-_]|$)", re.I)

    def row(tag, entry):
        if entry not in table:
            return f"| `{tag}` | no entry | - | - | - |"
        model = table[entry]
        match = size.search(model)
        kept = not match or float(match.group(1)) < const["CPU_MODEL_PARAM_LIMIT"]
        weights = "fp32 only" if model in const["FP32_ONLY_MODELS"] else "-"
        return (f"| `{tag}` | `{entry}` | `{model}` | {weights} | "
                f"{'kept' if kept else 'removed'} |")

    shown = {tag.split("-")[0] for tag in LEADERS}
    rows = [row(tag, tag.split("-")[0]) for tag in LEADERS]
    rows += [row(tag, tag) for tag in sorted(table) if tag not in shown]
    return ["| Tag | Entry | Model | Weights | With `cpu_models_only` |",
            "| :--- | :--- | :--- | :--- | :--- |"] + rows


def table_under(page, heading):
    """The data rows of the first table under ``heading``, as lists of cells."""
    body = read(page).split(f"\n{heading}\n", 1)[1]
    rows = []
    for line in body.splitlines():
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
        elif rows:
            break
    return rows[2:]


init_src = read("ovos_stt_plugin_onnxasr/__init__.py")
init = ast.parse(init_src)
defaults_tree = ast.parse(read("ovos_stt_plugin_onnxasr/defaults.py"))
const = constants(defaults_tree)
const.update(constants(init))
table = registry(defaults_tree, const)

if "--print-languages" in sys.argv:
    print("\n".join(language_rows(table, const)))
    sys.exit(0)

pages = ["README.md"] + sorted(f"docs/{p.name}" for p in (ROOT / "docs").glob("*.md"))
pyproject = read("pyproject.toml")
dist = re.search(r'^name = "([^"]+)"', pyproject, re.M).group(1)
plugin_id, target = re.search(
    r'\[project\.entry-points\."opm\.stt"\]\n"([^"]+)" = "([^"]+)"', pyproject).groups()
extras = re.findall(r"^(\w+) = \[",
                    pyproject.split("[project.optional-dependencies]")[1]
                    .split("\n[")[0], re.M)

# config keys and defaults
keys = {node.args[0].value for node in ast.walk(init)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.config.get"}
functions = {n.name: n for n in ast.walk(init) if isinstance(n, ast.FunctionDef)}


def parsed_none(name):
    """What a ``_parse_*`` method returns for an unset key."""
    for node in ast.walk(functions[name]):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "value is None":
            return ast.literal_eval(node.body[0].value)
    errors.append(f"{name} has no 'value is None' branch")


def shown(value):
    return "none" if value is None else f"`{json.dumps(value)}`"


def get_default(key):
    """The second argument of every ``self.config.get(key)`` call, or None."""
    found = {ast.unparse(n.args[1]) if len(n.args) > 1 else "None"
             for n in ast.walk(init)
             if isinstance(n, ast.Call) and ast.unparse(n.func) == "self.config.get"
             and n.args[0].value == key}
    check(len(found) == 1, f"{key} has {len(found)} defaults: {sorted(found)}")
    return ast.literal_eval(min(found, default="None"))


model_dir = re.search(r'xdg_data_home\(\), "([^"]+)"\)', init_src).group(1)
expected = {
    "model": "none" if 'self.config.get("model") or None' in init_src else "?",
    "lang2model": "`{}`" if 'self.config.get("lang2model") or {}' in init_src else "?",
    "quantization": shown(get_default("quantization")),
    "providers": shown(get_default("providers")),
    "provider_options": shown(get_default("provider_options")),
    # read as a truth value, so an unset key is off
    "use_cuda": "`true`" if get_default("use_cuda") else "`false`",
    "model_dir": f"`~/.local/share/{model_dir}`",
    "max_loaded_models": shown(parsed_none("_parse_max_loaded_models")),
    "pad_to_seconds": shown(parsed_none("_parse_pad_to_seconds")),
    "mask_pad_to_seconds": shown(parsed_none("_parse_pad_to_seconds")),
    "cpu_models_only": shown(parsed_none("_parse_cpu_models_only")),
}
rows = {r[0].strip("`"): r[1] for r in table_under("README.md", "## Configuration")}
check(set(rows) == keys | {"lang"},
      f"README key table differs from the source: {sorted(set(rows) ^ (keys | {'lang'}))}")
for key, default in expected.items():
    check(rows.get(key) == default,
          f"README default of {key}: {rows.get(key)!r}, source says {default!r}")
print(f"config keys compared: {len(rows)}")

# JSON blocks: engine id and keys
blocks = 0
for page in pages:
    for block in re.findall(r"```json\n(.*?)```", read(page), re.S):
        stt = json.loads(block)["stt"]
        blocks += 1
        check(stt.get("module", plugin_id) == plugin_id, f"{page}: wrong module")
        check(set(stt) - {"module"} == {plugin_id}, f"{page}: wrong section name")
        unknown = set(stt.get(plugin_id, {})) - keys
        check(not unknown, f"{page}: unknown keys {sorted(unknown)}")
print(f"mycroft.conf blocks compared: {blocks}")

# install lines and Python example
installs = 0
for page in pages + ["AGENTS.md"]:
    for name, extra in re.findall(r'"(ovos-stt[\w-]+)\[(\w+)\]"', read(page)):
        installs += 1
        check(name == dist and extra in extras, f"{page}: no {name}[{extra}]")
example = re.search(r"```python\n(.*?)```", read("README.md"), re.S).group(1)
compile(example, "README example", "exec")
module, cls = target.split(":")
check(f"from {module} import {cls}" in example, "README example imports another name")
check([a.arg for a in functions["execute"].args.args] == ["self", "audio", "language"],
      "execute() has another signature")
print(f"install lines compared: {installs}; Python example compiled")

# language table
want = language_rows(table, const)
want_rows = [[c.strip() for c in line.strip("|").split("|")] for line in want[2:]]
have_rows = table_under("docs/languages.md", "## Registry")
check(have_rows == want_rows, "docs/languages.md table differs from defaults.py; "
      "first difference: " + str(next((p for p in zip(have_rows, want_rows) if p[0] != p[1]),
                                      (len(have_rows), len(want_rows)))))
print(f"registry entries: {len(table)}; rows compared: {len(have_rows)}")

# model types and short names
shims = ast.parse(read("ovos_stt_plugin_onnxasr/_shims/__init__.py"))
added = {key.value for node in ast.walk(shims)
         if isinstance(node, ast.FunctionDef) and node.name.startswith("build_")
         for ret in ast.walk(node) if isinstance(ret, ast.Return)
         for key in ret.value.keys}
listed = {name for row in table_under("docs/models.md", "## Model types that the plugin adds")
          for name in re.findall(r"`([^`]+)`", row[1])}
check(listed == added, f"docs/models.md model types differ: {sorted(listed ^ added)}")
repos = constants(ast.parse(read("ovos_stt_plugin_onnxasr/_shims/_model_repos.py")))["MODEL_REPOS"]
have = {r[0].strip("`"): r[1].strip("`")
        for r in table_under("docs/models.md", "## Short names")}
check(have == repos, "docs/models.md short names differ from _model_repos.py")
print(f"model types compared: {len(added)}; short names compared: {len(repos)}")

# constants and facts from other source files
docker = read("Dockerfile")
entry = read("docker-entrypoint.sh")
compose = read("docker-compose.yml")
workflow = read(".github/workflows/docker.yml")
cap = re.search(r'"onnx_asr\[hub\](>=[^"]+)"', pyproject).group(1)
port = re.search(r"^EXPOSE (\d+)", docker, re.M).group(1)
prefetch = re.search(r'config\.get\("model", "([^"]+)"\)', entry).group(1)
hf_home = re.search(r"^ENV HF_HOME=(\S+)", docker, re.M).group(1)
threads = re.search(r"^ENV OMP_NUM_THREADS=(\d+)", docker, re.M).group(1)
mem = re.search(r"mem_limit: (\S+)", compose).group(1)
facts = {
    "docs/configuration.md": [
        f"`{const['DEFAULT_MODEL']}`", f"`{const['DEFAULT_CPU_MODEL']}`",
        f"{const['FAILED_MODEL_RETRY_SECONDS']} seconds",
        f"{const['CPU_MODEL_PARAM_LIMIT']}b", f"`{const['ENV_PREFIX']}<LANG>`",
        "559 ms", "186 ms"],
    "docs/docker.md": [
        f"-p {port}:{port}", f"`{prefetch}`", f"`{hf_home}`",
        f"`OMP_NUM_THREADS={threads}`", ":dev", f"/home/ovos/.local/share/{model_dir}"],
    "docs/deployment.md": [f"`mem_limit: {mem}`", "`/status`", "loading onnx-asr model:"],
    "AGENTS.md": [f"`{cap}`", "pytest test/ -v"],
}
for page, strings in facts.items():
    for string in strings:
        check(string in read(page), f"{page} does not hold {string!r}")
check("559 ms" in init_src and "186 ms" in init_src, "the measurement left __init__.py")
check('"--mcp"' in docker and '"--port", "%s"' % port in docker, "Dockerfile entry point differs")
check("value=dev,enable=" in workflow, "the docker workflow builds no dev tag")
check("loading onnx-asr model:" in init_src, "the log line left __init__.py")
print(f"facts compared: {sum(map(len, facts.values()))}")

for error in errors:
    print("DIFF:", error)
print(f"pages read: {len(pages)}; differences: {len(errors)}")
sys.exit(1 if errors else 0)
