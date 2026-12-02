"""Launch the real Tkinter preview on a controlled local CSV for manual UI verification."""
from pathlib import Path
import sys
import os
import ctypes
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import app_preprocess
from app_preprocess import App


def main() -> None:
    path = Path("artifacts/post_release_browser_2026_12_01/native_source.csv").resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"signal": [float(i % 9) for i in range(72)],
                      "second": [i % 7 + 1 for i in range(72)],
                      "target": [i % 2 for i in range(72)]}).to_csv(path, index=False)
    app = App()
    if os.environ.get("NATIVE_SAVE_FAIL") == "1":
        original_export = app_preprocess.export_preview_png
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                       ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        kernel.CreateFileW.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        first_write = [True]

        def fail_once_from_real_file_lock(preview, selected_path):
            if not first_write[0]:
                return original_export(preview, selected_path)
            first_write[0] = False
            if Path(selected_path).exists():
                raise RuntimeError("Choose a new controlled output path for the lock test")
            handle = kernel.CreateFileW(selected_path, 0x40000000, 0, None, 1, 0x80, None)
            if handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                return original_export(preview, selected_path)
            finally:
                kernel.CloseHandle(handle)

        app_preprocess.export_preview_png = fail_once_from_real_file_lock
    app._load_path(str(path))
    app.v_target.set("target")
    app.v_task.set("classification")
    app.notebook.select(app.tab_analysis)
    app._start_analysis()

    def ready() -> None:
        if app.analysis is None:
            app.root.after(200, ready)
            return
        rows = app.tree_analysis.get_children()
        if not rows:
            raise RuntimeError("No analyzed rows in the real desktop app")
        app.tree_analysis.selection_set(rows[0])
        # Keep the graph and its Save button within the 1080-pixel test desktop.
        app.root.tk.call("tk", "scaling", 1.0)
        app._show_preview()

    app.root.after(250, ready)
    app.run()


if __name__ == "__main__":
    main()
