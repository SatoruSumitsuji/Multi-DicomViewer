"""Launch the app:  python -m multi_dicomviewer [initial_folder]"""
import sys

if __name__ == "__main__":
    # (a spawned worker process re-imports this as __mp_main__: no window)
    import multiprocessing
    multiprocessing.freeze_support()
    from multi_dicomviewer.app import main
    raise SystemExit(main(sys.argv))
