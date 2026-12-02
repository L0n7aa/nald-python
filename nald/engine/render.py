import os
import re

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
_MARK = re.compile(r"@@([A-Z0-9_]+)@@")


def num(x):
    return format(x, ".16g")


def render_file(path, **values):
    with open(path) as f:
        text = f.read()
    needed = set(_MARK.findall(text))
    missing, unused = needed - set(values), set(values) - needed
    if missing or unused:
        raise KeyError(f"template '{os.path.basename(path)}': valuesless markers={sorted(missing)}, "
                       f"unused values={sorted(unused)}")
    return _MARK.sub(lambda m: str(values[m.group(1)]), text)


def render(name, **values):
    return render_file(os.path.join(TEMPLATE_DIR, name), **values)