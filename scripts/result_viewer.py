"""Open generated results in the operating system's associated viewer."""

import os
import tempfile
import webbrowser
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def result_destination(path):
    """Write a standalone result without overwriting a file held open by its viewer."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".",
                                     suffix=".saving" + path.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    try:
        os.replace(temporary, path)
    except PermissionError:
        print(f"Could not replace {path.name}; the new result is {temporary}")


def open_result(path):
    path = Path(path).resolve()
    pending = list(path.parent.glob(path.stem + ".*.saving" + path.suffix))
    pending += list(path.parent.glob(path.stem + ".saving" + path.suffix))
    candidates = [candidate for candidate in [path, *pending] if candidate.is_file()]
    if candidates:
        path = max(candidates, key=lambda candidate: candidate.stat().st_mtime_ns)
    print(f"Result: {path}")
    if not path.is_file():
        print("Result file is missing.")
        return
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(path))
        elif not webbrowser.open(path.as_uri()):
            print("Open the saved file manually to view the result.")
    except OSError as error:
        print(f"Could not open the viewer: {error}. Open the saved file manually.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", help="saved plot or CSV to open")
    args = parser.parse_args()
    if args.path is None:
        parser.print_help()
    else:
        open_result(args.path)
