"""Query the Vulkan loader in a short-lived process, isolating vendor driver failures."""
import ctypes as c
import sys

U32, U64, Ptr = c.c_uint32, c.c_uint64, c.c_void_p


class InstanceInfo(c.Structure):
    _fields_ = [("type", U32), ("next", Ptr), ("flags", U32), ("app", Ptr),
                ("layers", U32), ("layer_names", Ptr), ("extensions", U32), ("extension_names", Ptr)]


class MemoryType(c.Structure):
    _fields_ = [("flags", U32), ("index", U32)]


class Heap(c.Structure):
    _fields_ = [("size", U64), ("flags", U32)]


class Memory(c.Structure):
    _fields_ = [("type_count", U32), ("types", MemoryType * 32), ("count", U32), ("heaps", Heap * 16)]


class Properties(c.Structure):
    # VkPhysicalDeviceProperties has a fixed ABI. Reserve space for the remaining
    # UUID, limits and sparse properties without interpreting them.
    _fields_ = [("api", U32), ("driver", U32), ("vendor", U32), ("id", U32),
                ("kind", U32), ("name", c.c_char * 256), ("rest", U64 * 512)]


def gpu_bytes():
    """-1 for no hardware device, 0 for shared memory, otherwise largest discrete GPU."""
    vk = c.WinDLL("vulkan-1.dll", winmode=0x800) if sys.platform == "win32" else c.CDLL("libvulkan.so.1")
    instance = Ptr()
    if vk.vkCreateInstance(c.byref(InstanceInfo(type=1)), None, c.byref(instance)): return -1
    try:
        count = U32()
        query = vk.vkEnumeratePhysicalDevices
        if query(instance, c.byref(count), None) or not count.value: return -1
        devices = (Ptr * count.value)()
        if query(instance, c.byref(count), devices): return -1
        best = -1
        for device in devices[:count.value]:
            props = Properties()
            vk.vkGetPhysicalDeviceProperties(Ptr(device), c.byref(props))
            if props.kind not in (1, 2, 3) or props.api < (1 << 22 | 2 << 12): continue
            best = max(best, 0)
            if props.kind == 2:
                mem = Memory()
                vk.vkGetPhysicalDeviceMemoryProperties(Ptr(device), c.byref(mem))
                best = max(best, sum(h.size for h in mem.heaps[:mem.count] if h.flags & 1))
        return best
    finally:
        vk.vkDestroyInstance(instance, None)


def main():
    try:
        from .bootstrap import say
        say(str(gpu_bytes()))
    except (OSError, AttributeError):
        return 1
    return 0
