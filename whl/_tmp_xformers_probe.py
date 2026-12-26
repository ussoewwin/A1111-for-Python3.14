import importlib.util
import sys
print("xformers_spec", importlib.util.find_spec("xformers"))
for name in ("xformers", "xformers.ops"):
    try:
        __import__(name)
        print(name, "OK")
    except Exception as e:
        print(name, type(e).__name__, str(e)[:200])
