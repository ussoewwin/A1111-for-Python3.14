import distutils
print("file", distutils.__file__)
print("version", getattr(distutils, "__version__", None))
from distutils.version import StrictVersion
print("StrictVersion", StrictVersion)
