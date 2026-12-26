# distutils.version for Python 3.14 compatibility

class StrictVersion:
    """Strict version comparison"""
    def __init__(self, vstring):
        self.vstring = vstring
        # Simplified implementation for compatibility
        pass

    def __str__(self):
        return self.vstring

    def __repr__(self):
        return f"StrictVersion('{self.vstring}')"

    def __eq__(self, other):
        if isinstance(other, str):
            return self.vstring == other
        return self.vstring == getattr(other, 'vstring', None)

    def __lt__(self, other):
        if isinstance(other, str):
            return self.vstring < other
        return self.vstring < getattr(other, 'vstring', '')

    def __le__(self, other):
        return self == other or self < other

    def __gt__(self, other):
        return not self <= other

    def __ge__(self, other):
        return not self < other
