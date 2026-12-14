import importlib, os, sys, traceback

os.environ["PATH"] = "/data/home/leyangxue/roof142/venv/bin:" + os.environ.get("PATH", "")  # JIT needs ninja from the venv

STAGES = ("env", "kmat", "calib", "sweep", "serial", "sdiag", "fcheck", "ep4", "ep8", "ep4t", "ep8t", "src", "rdiag", "eps4", "eps8", "rdiag2", "rdiag3", "sgsetup", "qwmoe", "qwsmoke", "qwauto", "numa", "eng", "eng2")


def main():
    stage = sys.argv[1]
    if stage not in STAGES:
        print("unknown stage", stage)
        return 2
    try:
        os.environ["ROOF142_STAGE"] = stage
        mod = importlib.import_module("roofbench." + {"env": "envdump", "serial": "sweep", "ep4": "ep", "ep8": "ep", "ep4t": "ep", "ep8t": "ep", "eps4": "ep", "eps8": "ep", "qwsmoke": "qwmoe", "qwauto": "qwmoe", "eng2": "eng", "eng2": "eng", "src": "srcdump"}.get(stage, stage))
        rc = mod.main(sys.argv[2:]) if sys.argv[2:] else mod.main()
    except Exception:
        traceback.print_exc()
        rc = 1
    import torch
    torch.cuda.synchronize()
    print("STAGE_DONE rc=%s" % rc, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
