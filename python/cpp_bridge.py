"""ctypes adapter for the original C++ solver (same public s_to_p/p_to_s API)."""
import ctypes
from pathlib import Path
import numpy as np
from CustomParallelAnkle import ROOT, KinematicsError

class CppAnkle:
    def __init__(self,path=None):
        self.lib=ctypes.CDLL(str(path or ROOT/'build_validation/libankle.so'))
        ptr=ctypes.POINTER(ctypes.c_double)
        self.lib.ankle_convert.argtypes=[ctypes.c_int,ptr,ptr]
        self.lib.ankle_convert.restype=ctypes.c_int
        self.lib.ankle_last_error.restype=ctypes.c_char_p

    def convert(self,q,v,tau,inverse=True):
        x=np.ascontiguousarray(np.r_[q,v,tau],dtype=np.float64)
        if x.shape!=(12,):raise ValueError('Expected 4 positions, velocities and torques')
        out=np.empty(12,dtype=np.float64);ptr=ctypes.POINTER(ctypes.c_double)
        status=self.lib.ankle_convert(int(inverse),x.ctypes.data_as(ptr),out.ctypes.data_as(ptr))
        if status:raise KinematicsError(self.lib.ankle_last_error().decode())
        return tuple(out.reshape(3,4))
