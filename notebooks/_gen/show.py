import os, sys, nbformat
sys.stdout.reconfigure(encoding="utf-8")
nb=nbformat.read(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "%s.ipynb" % sys.argv[1]), 4)
n=int(sys.argv[2]) if len(sys.argv)>2 else 1500
for c in nb.cells:
    if c.cell_type=="code":
        for o in c.outputs:
            t=o.get("text") or (o.get("ename","")+": "+o.get("evalue","")) if o.get("output_type")!="display_data" else "[figure]"
            print("---", t[:n])
