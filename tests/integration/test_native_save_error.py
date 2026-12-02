"""Exercise the real Tk preview Save callback with a filesystem write error."""

from unittest.mock import Mock

import pandas as pd
import pytest


def test_preview_save_write_failure_is_actionable_and_window_remains_usable(tmp_path, monkeypatch):
    import tkinter
    from app_preprocess import App

    try:
        app = App()
    except tkinter.TclError as exc:
        pytest.skip(f"Tkinter display unavailable: {exc}")
    try:
        app.root.withdraw()
        app.df = pd.DataFrame({"signal": [float(i % 9) for i in range(30)],
                               "target": [i % 2 for i in range(30)]})
        app.v_target.set("target")
        app.v_task.set("classification")
        app.analysis = object()  # No explicit choice: preview_for_choice uses the live frame.
        app.tree_analysis.unbind("<<TreeviewSelect>>")
        app.tree_analysis.configure(columns=("colonne",))
        row = app.tree_analysis.insert("", "end", values=("signal",))
        app.tree_analysis.selection_set(row)
        early_errors = Mock()
        monkeypatch.setattr(app.messagebox, "showerror", early_errors)
        app._show_preview()
        assert not early_errors.called, early_errors.call_args
        preview = next(w for w in app.root.winfo_children()
                       if isinstance(w, tkinter.Toplevel) and w.title().startswith("Aperçu avant"))
        button = next(w for w in preview.winfo_children()
                      if isinstance(w, app.ttk.Button) and w.cget("text") == "Enregistrer le graphique (PNG)")

        blocked = tmp_path / "blocked.png"
        blocked.mkdir()  # A real OS write to this directory path must fail.
        destination = [str(blocked)]
        monkeypatch.setattr(app.filedialog, "asksaveasfilename", lambda **_kwargs: destination[0])
        errors = Mock()
        infos = Mock()
        monkeypatch.setattr(app.messagebox, "showerror", errors)
        monkeypatch.setattr(app.messagebox, "showinfo", infos)

        button.invoke()
        errors.assert_called_once()
        title, message = errors.call_args.args
        assert title == "Export impossible"
        assert "Choisissez un autre emplacement" in message
        assert blocked.is_dir()
        infos.assert_not_called()
        assert preview.winfo_exists()

        destination[0] = str(tmp_path / "recovered.png")
        button.invoke()
        assert (tmp_path / "recovered.png").stat().st_size > 1000
        errors.assert_called_once()
        infos.assert_not_called()
    finally:
        app.root.destroy()
