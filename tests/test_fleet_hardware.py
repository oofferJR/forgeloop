"""Batch-12: the fleet hardware profiler (forgeloop/fleet/hardware.py + bandwidth.py) + fixtures.

Hermetic by construction. Not one test here spawns a real tool, touches a GPU, reads a driver or
goes near the network: every OS-specific parser is exercised against CANNED output copied from the
shape the real tool prints, and every call that would reach the outside world goes through the
injectable ``runner``. That is the whole reason ``detect()`` takes a runner — this file drives a
Linux+ROCm box, an Apple M-series laptop, a dual-3090 workstation and a machine with no tools at all
from whatever single machine happens to be running pytest.

The benchmarks are exercised once each with a deliberately tiny budget. The assertions are about
TERMINATION and TYPE (a float or an honest ``None``), never about magnitude: asserting a bandwidth
threshold would make the suite fail on a slow CI runner, and a benchmark that must hit a number is
a benchmark that will eventually be tuned to hit it."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import pytest

from forgeloop.fleet import bandwidth as bw
from forgeloop.fleet import hardware as hw
from forgeloop.fleet.types import CpuInfo, HardwareProfile
from forgeloop.fleet.util import GIB, MIB

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "hardware"
FIXTURE_NAMES = [
    "rtx2080-mobile-8gb-16gb",
    "rtx4090-24gb-64gb",
    "rtx3060-12gb-32gb",
    "m4-max-128gb-unified",
    "cpu-only-256gb",
    "dual-rtx3090-48gb",
]


def fake_runner(responses: Dict[str, str]):
    """A runner that returns canned text for the first key that appears in the joined command.

    Keys are matched as substrings of ``" ".join(cmd)`` so a test can key on the distinguishing
    part of an invocation (``"--query-gpu=index,compute_cap"``) without restating the whole
    argument list. Anything unmatched returns ``""`` — i.e. "that tool is not installed here",
    which is the single most important state to be able to simulate."""
    def run(cmd: List[str], timeout: float) -> str:
        joined = " ".join(cmd)
        for key, value in responses.items():
            if key in joined:
                return value
        return ""
    return run


EMPTY_RUNNER = fake_runner({})


# =============================================================================================
# CPU parsers
# =============================================================================================
PROC_CPUINFO = """processor\t: 0
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 165
model name\t: Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz
stepping\t: 2
cpu MHz\t\t: 2592.000
cache size\t: 12288 KB
physical id\t: 0
siblings\t: 12
core id\t\t: 0
cpu cores\t: 6
flags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sse sse2 ssse3 sse4_1 sse4_2 avx avx2 fma bmi1 bmi2
bugs\t\t: spectre_v1 spectre_v2

processor\t: 1
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz
cpu MHz\t\t: 2592.000
physical id\t: 0
siblings\t: 12
core id\t\t: 0
cpu cores\t: 6
flags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sse sse2 ssse3 sse4_1 sse4_2 avx avx2 fma bmi1 bmi2

processor\t: 2
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz
cpu MHz\t\t: 2592.000
physical id\t: 0
siblings\t: 12
core id\t\t: 1
cpu cores\t: 6
flags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sse sse2 ssse3 sse4_1 sse4_2 avx avx2 fma bmi1 bmi2
"""


def test_proc_cpuinfo_counts_physical_cores_by_distinct_core_id():
    cpu = hw._parse_proc_cpuinfo(PROC_CPUINFO)
    assert cpu.logical_cores == 3          # three "processor:" blocks in this excerpt
    assert cpu.physical_cores == 2         # (0,0) appears twice via SMT; (0,1) is the second core
    assert cpu.vendor == "GenuineIntel"
    assert "i7-10750H" in cpu.model
    assert {"avx", "avx2", "fma"} <= cpu.flags
    assert cpu.isa_tier == "avx2"
    # "cache size" is the LAST-LEVEL cache on modern x86, so it must land in l3, not l2. A 12 MB
    # figure in l2_bytes would be a factor-of-eight lie about this CPU.
    assert cpu.l3_bytes == 12288 * 1024
    assert cpu.l2_bytes == 0               # /proc/cpuinfo does not publish the real L2
    assert cpu.base_mhz == pytest.approx(2592.0)   # a spot reading, the only clock the file has


def test_proc_cpuinfo_falls_back_to_cpu_cores_when_core_ids_are_absent():
    # Containers and many VMs strip physical/core id. The fallback must not report SMT threads as
    # physical cores.
    text = "processor\t: 0\ncpu cores\t: 4\n\nprocessor\t: 1\ncpu cores\t: 4\n"
    cpu = hw._parse_proc_cpuinfo(text)
    assert cpu.logical_cores == 2
    assert cpu.physical_cores == 4


def test_proc_cpuinfo_reads_arm_features_line():
    text = ("processor\t: 0\nModel\t\t: Raspberry Pi 5\n"
            "Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp\n")
    cpu = hw._parse_proc_cpuinfo(text)
    assert "asimd" in cpu.flags
    assert cpu.isa_tier == "neon"
    assert cpu.model == "Raspberry Pi 5"


def test_empty_cpuinfo_is_all_zeros_not_a_crash():
    cpu = hw._parse_proc_cpuinfo("")
    assert cpu.logical_cores == 0 and cpu.physical_cores == 0 and cpu.flags == set()


LSCPU = """Architecture:                    x86_64
CPU op-mode(s):                  32-bit, 64-bit
Byte Order:                      Little Endian
CPU(s):                          32
On-line CPU(s) list:             0-31
Thread(s) per core:              2
Core(s) per socket:              16
Socket(s):                       1
NUMA node(s):                    2
Vendor ID:                       AuthenticAMD
Model name:                      AMD Ryzen 9 7950X 16-Core Processor
CPU MHz:                         3000.000
CPU max MHz:                     5881.0000
L1d cache:                       512 KiB
L2 cache:                        16 MiB
L3 cache:                        64 MiB
Flags:                           fpu vme de avx avx2 avx512f avx512dq avx512bw fma
"""


def test_lscpu_fills_caches_clocks_and_numa():
    cpu = hw._parse_lscpu(LSCPU)
    assert cpu.arch == "x86_64"
    assert cpu.logical_cores == 32
    assert cpu.physical_cores == 16        # cores/socket x sockets, not threads
    assert cpu.l2_bytes == 16 * MIB
    assert cpu.l3_bytes == 64 * MIB
    assert cpu.max_mhz == pytest.approx(5881.0)
    assert cpu.numa_nodes == 2
    assert cpu.isa_tier == "avx512"


def test_lscpu_ignores_labels_it_does_not_know():
    cpu = hw._parse_lscpu("Vulnerability Meltdown:  Not affected\nSomething else: 12\n")
    assert cpu == CpuInfo()  # nothing recognized means nothing claimed


def test_merge_cpu_fills_gaps_without_overriding_and_keeps_the_larger_numa():
    base = CpuInfo(model="from /proc", logical_cores=8, flags={"avx"}, numa_nodes=1)
    extra = CpuInfo(model="from lscpu", l3_bytes=32 * MIB, flags={"avx2"}, numa_nodes=4)
    merged = hw._merge_cpu(base, extra)
    assert merged.model == "from /proc"    # the more trustworthy source wins
    assert merged.l3_bytes == 32 * MIB     # the gap is filled
    assert merged.flags == {"avx", "avx2"}
    assert merged.numa_nodes == 4          # 1 is the neutral default, so the observation wins


WIN32_PROCESSOR_SINGLE = json.dumps({
    "Name": "Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz",
    "Manufacturer": "GenuineIntel",
    "NumberOfCores": 6,
    "NumberOfLogicalProcessors": 12,
    "MaxClockSpeed": 2592,
    "L2CacheSize": 1536,
    "L3CacheSize": 12288,
    "Architecture": 9,
})

WIN32_PROCESSOR_DUAL = json.dumps([
    {"Name": "Intel(R) Xeon(R) Gold 6438Y+", "Manufacturer": "GenuineIntel",
     "NumberOfCores": 32, "NumberOfLogicalProcessors": 64, "MaxClockSpeed": 4000,
     "L2CacheSize": 65536, "L3CacheSize": 61440, "Architecture": 9},
    {"Name": "Intel(R) Xeon(R) Gold 6438Y+", "Manufacturer": "GenuineIntel",
     "NumberOfCores": 32, "NumberOfLogicalProcessors": 64, "MaxClockSpeed": 4000,
     "L2CacheSize": 65536, "L3CacheSize": 61440, "Architecture": 9},
])


def test_win32_processor_single_socket():
    cpu = hw._parse_win32_processor_json(WIN32_PROCESSOR_SINGLE)
    assert cpu.physical_cores == 6 and cpu.logical_cores == 12
    assert cpu.l2_bytes == 1536 * 1024 and cpu.l3_bytes == 12288 * 1024
    assert cpu.max_mhz == 2592.0
    assert cpu.base_mhz == 0.0             # a rated ceiling is never reported as a base clock
    assert cpu.arch == "x86_64"


def test_win32_processor_sums_across_sockets():
    cpu = hw._parse_win32_processor_json(WIN32_PROCESSOR_DUAL)
    assert cpu.physical_cores == 64 and cpu.logical_cores == 128
    assert cpu.model == "Intel(R) Xeon(R) Gold 6438Y+"


def test_win32_processor_survives_non_json():
    # WMI unhealthy, or PowerShell printed an error where the JSON should have been.
    assert hw._parse_win32_processor_json("Get-CimInstance : Access denied") == CpuInfo()
    assert hw._parse_win32_processor_json("") == CpuInfo()


SYSCTL_MACOS = """machdep.cpu.brand_string: Apple M4 Max
hw.physicalcpu: 16
hw.logicalcpu: 16
hw.memsize: 137438953472
"""


def test_sysctl_kv_accepts_both_separators():
    assert hw._parse_sysctl_kv(SYSCTL_MACOS)["hw.memsize"] == "137438953472"
    assert hw._parse_sysctl_kv("vm.swappiness = 60")["vm.swappiness"] == "60"


def test_sysctl_flags_normalize_apple_naming_and_ignore_zeros():
    text = """hw.optional.neon: 1
hw.optional.arm.FEAT_DotProd: 1
hw.optional.arm.FEAT_I8MM: 1
hw.optional.arm.FEAT_SME: 0
hw.optional.floatingpoint: 1
"""
    flags = hw._parse_sysctl_cpu_flags(text)
    assert {"neon", "asimd", "dotprod", "i8mm"} <= flags
    assert "sme" not in flags              # present but zero means the feature is NOT there
    assert CpuInfo(flags=flags).isa_tier == "neon"


def test_sysctl_flags_on_an_intel_mac():
    flags = hw._parse_sysctl_cpu_flags("hw.optional.avx2_0: 1\nhw.optional.avx512f: 1\n")
    assert {"avx2", "avx512f"} <= flags
    assert CpuInfo(flags=flags).isa_tier == "avx512"


@pytest.mark.parametrize("model, expected", [
    ("AMD Ryzen 9 5950X 16-Core Processor", {"avx", "avx2"}),
    ("AMD EPYC 7763 64-Core Processor", {"avx", "avx2"}),
    ("Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz", {"avx", "avx2"}),
    ("Intel(R) Core(TM) i5-4590 CPU @ 3.30GHz", {"avx", "avx2"}),   # Haswell, 4th gen
    ("Intel(R) Core(TM) i7-2600 CPU @ 3.40GHz", {"avx"}),           # Sandy Bridge, pre-AVX2
    ("Intel(R) Xeon(R) Gold 6438Y+", set()),                        # varies within the family
    ("Intel(R) Celeron(R) N4020", set()),
    ("", set()),
])
def test_model_string_inference_is_conservative(model, expected):
    assert hw._infer_x86_flags_from_model(model) == expected


def test_model_string_inference_never_claims_avx512_or_amx():
    for model in ("Intel(R) Xeon(R) Platinum 8480+", "AMD Ryzen 9 7950X 16-Core Processor",
                  "Intel(R) Core(TM) i9-11900K"):
        inferred = hw._infer_x86_flags_from_model(model)
        assert not any(f.startswith(("avx512", "amx")) for f in inferred)


def test_windows_isa_flags_reports_only_what_the_probe_confirms():
    # PF_AVX (39) and PF_AVX2 (40) present, PF_AVX512F (41) absent.
    present = {3, 6, 10, 39, 40}
    flags = hw._windows_isa_flags(probe=lambda ordinal: ordinal in present)
    assert {"avx", "avx2", "mmx", "sse", "sse2"} == flags
    assert "avx512f" not in flags
    assert CpuInfo(flags=flags).isa_tier == "avx2"


def test_windows_isa_flags_empty_probe_claims_nothing():
    assert hw._windows_isa_flags(probe=lambda ordinal: False) == set()


def test_windows_isa_flags_survive_a_probe_that_raises():
    def angry(ordinal: int) -> bool:
        raise OSError("no kernel32 here")
    assert hw._windows_isa_flags(probe=angry) == set()


# =============================================================================================
# Memory parsers
# =============================================================================================
PROC_MEMINFO = """MemTotal:       65780224 kB
MemFree:         1234560 kB
MemAvailable:   40123456 kB
Buffers:          204800 kB
Cached:         20480000 kB
HugePages_Total:       0
"""


def test_proc_meminfo_converts_kb_and_keeps_unitless_counters():
    info = hw._parse_proc_meminfo(PROC_MEMINFO)
    assert info["MemTotal"] == 65780224 * 1024
    assert info["MemAvailable"] == 40123456 * 1024
    assert info["HugePages_Total"] == 0     # no "kB" suffix, so no multiplier


DMIDECODE = """# dmidecode 3.3
Getting SMBIOS data from sysfs.
SMBIOS 3.3.0 present.

Handle 0x0037, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tError Correction Type: None
\tMaximum Capacity: 128 GB
\tNumber Of Devices: 4

Handle 0x0039, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0037
\tSize: 32 GB
\tForm Factor: DIMM
\tLocator: Controller0-ChannelA-DIMM0
\tBank Locator: BANK 0
\tType: DDR5
\tSpeed: 6000 MT/s
\tManufacturer: G Skill Intl
\tConfigured Memory Speed: 5600 MT/s

Handle 0x003B, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0037
\tSize: 32 GB
\tLocator: Controller0-ChannelB-DIMM0
\tBank Locator: BANK 2
\tType: DDR5
\tSpeed: 6000 MT/s
\tConfigured Memory Speed: 5600 MT/s

Handle 0x003D, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0037
\tSize: No Module Installed
\tLocator: Controller1-ChannelA-DIMM0
\tType: Unknown
"""


def test_dmidecode_prefers_configured_speed_and_counts_channels_not_modules():
    kind, speed, populated, channels = hw._parse_dmidecode_memory(DMIDECODE)
    assert kind == "ddr5"
    assert speed == 5600            # configured, not the 6000 the modules are rated for
    assert populated == 2           # the empty slot is not counted
    assert channels == 2            # ChannelA + ChannelB, even though 3 slots were described


def test_dmidecode_permission_failure_is_a_normal_empty_answer():
    # Unprivileged dmidecode writes to stderr and prints nothing usable; the runner gives us "".
    assert hw._parse_dmidecode_memory("") == ("", 0, 0, 0)


@pytest.mark.parametrize("labels, expected", [
    (["Controller0-ChannelA-DIMM0", "Controller0-ChannelB-DIMM0"], 2),
    (["P0 CHANNEL A", "P0 CHANNEL B", "P1 CHANNEL A", "P1 CHANNEL B"], 2),
    (["DIMM_A1", "DIMM_A2", "DIMM_B1", "DIMM_B2"], 2),
    (["DIMM 0", "DIMM 1"], 0),      # nothing names a channel -> unknown, NOT "2 modules"
    ([], 0),
])
def test_channels_from_locators(labels, expected):
    assert hw._channels_from_locators(labels) == expected


WIN32_PHYSICALMEMORY = json.dumps([
    {"Capacity": "17179869184", "Speed": 3200, "ConfiguredClockSpeed": 2933,
     "SMBIOSMemoryType": 26, "DeviceLocator": "ChannelA-DIMM0", "BankLabel": "BANK 0"},
    {"Capacity": "17179869184", "Speed": 3200, "ConfiguredClockSpeed": 2933,
     "SMBIOSMemoryType": 26, "DeviceLocator": "ChannelB-DIMM0", "BankLabel": "BANK 2"},
])


def test_win32_physicalmemory_handles_string_capacities_and_smbios_codes():
    total, kind, speed, modules, channels = hw._parse_win32_physicalmemory_json(
        WIN32_PHYSICALMEMORY)
    assert total == 32 * GIB
    assert kind == "ddr4"           # SMBIOS code 26
    assert speed == 2933            # configured beats rated
    assert modules == 2 and channels == 2


def test_win32_physicalmemory_ddr5_and_unknown_code():
    one = json.dumps({"Capacity": "34359738368", "Speed": 6000, "SMBIOSMemoryType": 34,
                      "DeviceLocator": "DIMM_A1"})
    total, kind, speed, modules, _channels = hw._parse_win32_physicalmemory_json(one)
    assert (total, kind, speed, modules) == (32 * GIB, "ddr5", 6000, 1)
    weird = json.dumps({"Capacity": "1024", "SMBIOSMemoryType": 999})
    assert hw._parse_win32_physicalmemory_json(weird)[1] == "unknown"


VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                              123456.
Pages active:                           1000000.
Pages inactive:                          200000.
Pages speculative:                        50000.
Pages throttled:                              0.
Pages wired down:                        800000.
Pages purgeable:                          10000.
"""


def test_vm_stat_reads_the_page_size_from_the_header():
    page, available = hw._parse_vm_stat(VM_STAT)
    assert page == 16384            # Apple Silicon; assuming 4096 would be a 4x error
    assert available == (123456 + 200000 + 50000 + 10000) * 16384


def test_vm_stat_without_a_header_is_dimensionless_and_refuses_to_guess():
    assert hw._parse_vm_stat("Pages free: 100.") == (0, 0)


# =============================================================================================
# GPU parsers
# =============================================================================================
NVIDIA_SMI = ("0, NVIDIA GeForce RTX 3090, 24576, 23001, 550.54.14, 4, 16\n"
              "1, NVIDIA GeForce RTX 3090, 24576, 24350, 550.54.14, 4, 8\n")


def test_nvidia_smi_csv_two_gpus():
    gpus = hw._parse_nvidia_smi_csv(NVIDIA_SMI)
    assert len(gpus) == 2
    assert gpus[0].name == "NVIDIA GeForce RTX 3090"
    assert gpus[0].vram_total_bytes == 24576 * MIB
    assert gpus[0].vram_available_bytes == 23001 * MIB
    assert gpus[0].driver_version == "550.54.14"
    assert (gpus[0].pcie_gen, gpus[0].pcie_width) == (4, 16)
    assert (gpus[1].index, gpus[1].pcie_width) == (1, 8)
    assert all(g.backend == "cuda" and g.vendor == "NVIDIA" for g in gpus)


def test_nvidia_smi_csv_tolerates_short_rows_and_na_cells():
    # An older driver that does not know pcie.link.* yields five columns; a VM hides the link state.
    short = "0, NVIDIA GeForce GTX 1080 Ti, 11264, 11000\n"
    gpu = hw._parse_nvidia_smi_csv(short)[0]
    assert gpu.vram_total_bytes == 11264 * MIB
    assert gpu.driver_version == "" and gpu.pcie_gen == 0
    na = "0, NVIDIA A100-SXM4-40GB, 40960, 40000, 535.104.05, [N/A], [Not Supported]\n"
    gpu = hw._parse_nvidia_smi_csv(na)[0]
    assert gpu.pcie_gen == 0 and gpu.pcie_width == 0


@pytest.mark.parametrize("text", [
    "No devices were found\n",
    "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
    "Field \"pcie.link.gen.current\" is not a valid field to query.\n",
    "Failed to initialize NVML: Driver/library version mismatch\n",
    "",
])
def test_nvidia_smi_error_prose_yields_zero_gpus(text):
    assert hw._parse_nvidia_smi_csv(text) == []


def test_nvidia_smi_compute_cap_is_a_separate_lookup():
    caps = hw._parse_nvidia_smi_compute_cap("0, 8.6\n1, 8.6\n")
    assert caps == {0: "8.6", 1: "8.6"}
    # Pre-495 drivers reject the field entirely; that must not become a fake capability.
    assert hw._parse_nvidia_smi_compute_cap(
        "Field \"compute_cap\" is not a valid field to query.\n") == {}


ROCM_MEM = json.dumps({
    "card0": {"VRAM Total Memory (B)": "25753026560", "VRAM Total Used Memory (B)": "10502144"},
    "card1": {"VRAM Total Memory (B)": "17163091968", "VRAM Total Used Memory (B)": "8388608"},
    "system": {"Driver version": "6.7.0"},
})
ROCM_NAMES = json.dumps({
    "card0": {"Card series": "Radeon RX 7900 XTX", "Card model": "0x744c",
              "Card vendor": "Advanced Micro Devices, Inc. [AMD/ATI]", "Card SKU": "D70301"},
    "card1": {"Card Series": "Radeon RX 7800 XT"},
})
ROCM_DRIVER = json.dumps({"system": {"Driver version": "6.7.0"}})


def test_rocm_smi_json_merges_memory_names_and_driver():
    gpus = hw._parse_rocm_smi_json(ROCM_MEM, ROCM_NAMES, ROCM_DRIVER)
    assert len(gpus) == 2                              # the "system" key is not a card
    assert gpus[0].vram_total_bytes == 25753026560
    assert gpus[0].vram_available_bytes == 25753026560 - 10502144
    assert gpus[0].name == "Radeon RX 7900 XTX"
    assert gpus[1].name == "Radeon RX 7800 XT"         # the other release's capitalization
    assert all(g.driver_version == "6.7.0" and g.backend == "rocm" for g in gpus)


def test_rocm_smi_without_the_optional_queries():
    gpus = hw._parse_rocm_smi_json(ROCM_MEM)
    assert len(gpus) == 2 and gpus[0].name == "" and gpus[0].driver_version == ""


def test_rocm_smi_missing_tool_is_zero_gpus():
    assert hw._parse_rocm_smi_json("", "", "") == []
    assert hw._parse_rocm_smi_json("rocm-smi: command not found") == []


XPU_SMI = json.dumps({"device_list": [
    {"device_id": 0, "device_name": "Intel(R) Arc(TM) A770 Graphics", "device_type": "GPU",
     "memory_physical_size_byte": 17179869184, "pci_bdf_address": "0000:03:00.0"},
    {"device_id": 1, "device_name": "Some Other Accelerator", "device_type": "NPU",
     "memory_physical_size_byte": 1073741824},
]})


def test_xpu_smi_json_keeps_gpus_only():
    gpus = hw._parse_xpu_smi_json(XPU_SMI)
    assert len(gpus) == 1
    assert gpus[0].name == "Intel(R) Arc(TM) A770 Graphics"
    assert gpus[0].vram_total_bytes == 16 * GIB
    assert gpus[0].backend == "sycl" and gpus[0].vendor == "Intel"


def test_xpu_smi_empty_and_malformed():
    assert hw._parse_xpu_smi_json("") == []
    assert hw._parse_xpu_smi_json("{\"device_list\": null}") == []


CLINFO = """Number of platforms                               1
  Platform Name                                   Intel(R) OpenCL Graphics
  Number of devices                               1
  Device Name                                     Intel(R) Arc(TM) A770 Graphics
  Device Vendor                                   Intel(R) Corporation
  Device Type                                     GPU
  Global memory size                              16704737280 (15.56GiB)
  Device Name                                     Intel(R) Core(TM) i7-13700K
  Device Vendor                                   Intel(R) Corporation
  Device Type                                     CPU
  Global memory size                              33538138112 (31.23GiB)
"""


def test_clinfo_last_resort_discovery_skips_cpu_devices():
    gpus = hw._parse_clinfo(CLINFO)
    assert len(gpus) == 1
    assert gpus[0].name == "Intel(R) Arc(TM) A770 Graphics"
    assert gpus[0].vram_total_bytes == 16704737280
    # OpenCL reports addressable memory, never free memory: do not pretend we know the free pool.
    assert gpus[0].vram_available_bytes == 0
    assert gpus[0].backend == "opencl"


SYSTEM_PROFILER_APPLE = json.dumps({"SPDisplaysDataType": [{
    "_name": "Apple M4 Max",
    "sppci_model": "Apple M4 Max",
    "spdisplays_vendor": "sppci_vendor_Apple",
    "sppci_device_type": "spdisplays_gpu",
    "sppci_cores": "40",
}]})

SYSTEM_PROFILER_DISCRETE = json.dumps({"SPDisplaysDataType": [{
    "_name": "AMD Radeon Pro 5500M",
    "sppci_model": "AMD Radeon Pro 5500M",
    "spdisplays_vram": "8 GB",
    "spdisplays_vendor": "sppci_vendor_AMD",
}]})


def test_apple_unified_vram_is_a_documented_fraction_of_ram_and_says_so():
    ram = 128 * GIB
    gpus = hw._parse_system_profiler_displays(SYSTEM_PROFILER_APPLE, ram)
    assert len(gpus) == 1
    gpu = gpus[0]
    assert gpu.unified_memory is True
    assert gpu.vram_total_bytes == int(ram * hw.APPLE_UNIFIED_VRAM_FRACTION)
    assert gpu.backend == "metal" and gpu.vendor == "Apple"
    # The estimate must travel with its derivation, in the record, not in a docstring.
    assert "ESTIMATE" in gpu.notes and "system RAM" in gpu.notes


def test_apple_unified_vram_stays_zero_when_ram_is_unknown():
    gpu = hw._parse_system_profiler_displays(SYSTEM_PROFILER_APPLE, 0)[0]
    assert gpu.vram_total_bytes == 0 and gpu.unified_memory is True
    assert "not measured" in gpu.notes.lower()


def test_discrete_mac_gpu_reports_its_real_pool_with_no_estimate_note():
    gpu = hw._parse_system_profiler_displays(SYSTEM_PROFILER_DISCRETE, 64 * GIB)[0]
    assert gpu.vram_total_bytes == 8 * GIB
    assert gpu.unified_memory is False
    assert gpu.notes == ""              # a real pool needs no caveat


def test_system_profiler_garbage_is_zero_gpus():
    assert hw._parse_system_profiler_displays("not json", 8 * GIB) == []
    assert hw._parse_system_profiler_displays("{}", 8 * GIB) == []


# =============================================================================================
# Storage parsers
# =============================================================================================
@pytest.mark.parametrize("name, rotational, expected", [
    ("nvme0n1", "0", "nvme"),
    ("nvme0n1", "", "nvme"),        # the name alone is conclusive
    ("sda", "0", "ssd"),
    ("sda", "1", "hdd"),
    ("dm-0", "", "unknown"),        # device-mapper: honest unknown
    ("", "", "unknown"),
])
def test_disk_kind_from_rotational(name, rotational, expected):
    assert hw._disk_kind_from_rotational(name, rotational) == expected


def test_windows_volume_json_accepts_friendly_strings_and_raw_ordinals():
    friendly = json.dumps({"MediaType": "SSD", "BusType": "NVMe", "FileSystem": "NTFS"})
    assert hw._parse_windows_volume_json(friendly) == ("nvme", "NTFS")
    ordinals = json.dumps({"MediaType": "4", "BusType": "17", "FileSystem": "NTFS"})
    assert hw._parse_windows_volume_json(ordinals) == ("nvme", "NTFS")
    sata_ssd = json.dumps({"MediaType": "4", "BusType": "11", "FileSystem": "NTFS"})
    assert hw._parse_windows_volume_json(sata_ssd) == ("ssd", "NTFS")
    spinning = json.dumps({"MediaType": "3", "BusType": "7", "FileSystem": "exFAT"})
    assert hw._parse_windows_volume_json(spinning) == ("hdd", "exFAT")


def test_windows_volume_unknown_media_is_not_guessed():
    unspecified = json.dumps({"MediaType": "0", "BusType": "8", "FileSystem": "ReFS"})
    assert hw._parse_windows_volume_json(unspecified) == ("unknown", "ReFS")
    assert hw._parse_windows_volume_json("") == ("unknown", "")


DISKUTIL_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
\t<key>BusProtocol</key>
\t<string>Apple Fabric</string>
\t<key>FilesystemType</key>
\t<string>apfs</string>
\t<key>MediaName</key>
\t<string>AppleAPFSMedia</string>
\t<key>SolidState</key>
\t<true/>
</dict>
</plist>
"""


def test_diskutil_plist_apple_fabric_is_nvme_class():
    assert hw._parse_diskutil_plist(DISKUTIL_PLIST) == ("nvme", "apfs")


def test_diskutil_plist_spinning_and_unknown():
    hdd = DISKUTIL_PLIST.replace("<true/>", "<false/>").replace("Apple Fabric", "USB")
    assert hw._parse_diskutil_plist(hdd)[0] == "hdd"
    no_flag = DISKUTIL_PLIST.replace("\t<key>SolidState</key>\n\t<true/>\n", "")
    assert hw._parse_diskutil_plist(no_flag)[0] == "unknown"
    assert hw._parse_diskutil_plist("not a plist") == ("unknown", "")


PROC_MOUNTS = """/dev/nvme0n1p2 / ext4 rw,relatime 0 0
/dev/nvme0n1p1 /boot/efi vfat rw,relatime 0 0
/dev/sda1 /mnt/big\\040disk xfs rw 0 0
tmpfs /run tmpfs rw,nosuid 0 0
"""


def test_filesystem_for_path_takes_the_longest_matching_mount():
    mounts = hw._parse_proc_mounts(PROC_MOUNTS)
    assert hw._filesystem_for_path(mounts, "/home/dev/.forgeloop/fleet") == "ext4"
    assert hw._filesystem_for_path(mounts, "/boot/efi/EFI") == "vfat"
    assert hw._filesystem_for_path(mounts, "/mnt/big disk/models") == "xfs"   # \040 decoded
    assert hw._filesystem_for_path([], "/anything") == ""


# =============================================================================================
# The Windows CIM bundle
# =============================================================================================
def test_windows_cim_script_is_one_query_and_only_interpolates_a_letter():
    script = hw._windows_cim_script("C")
    assert script.count("ConvertTo-Json") == 1          # one process, one payload
    assert "Win32_Processor" in script and "Win32_PhysicalMemory" in script
    assert "MSFT_PhysicalDisk" in script and "DeviceID='C:'" in script
    # Without a drive letter the storage half is omitted entirely rather than built with "".
    bare = hw._windows_cim_script("")
    assert "MSFT_PhysicalDisk" not in bare and "$vol = $null;" in bare


def test_split_windows_bundle_yields_per_section_text():
    payload = json.dumps({
        "processor": json.loads(WIN32_PROCESSOR_SINGLE),
        "memory": json.loads(WIN32_PHYSICALMEMORY),
        "volume": {"MediaType": "4", "BusType": "17", "FileSystem": "NTFS"},
    })
    sections = hw._split_windows_bundle(payload)
    assert hw._parse_win32_processor_json(sections["processor"]).physical_cores == 6
    assert hw._parse_win32_physicalmemory_json(sections["memory"])[0] == 32 * GIB
    assert hw._parse_windows_volume_json(sections["volume"]) == ("nvme", "NTFS")


def test_split_windows_bundle_maps_null_sections_to_empty_text():
    sections = hw._split_windows_bundle(json.dumps({"processor": [], "memory": [], "volume": None}))
    assert sections["volume"] == ""
    assert hw._split_windows_bundle("") == {"processor": "", "memory": "", "volume": ""}


def _timeout_then_succeed(payload: str):
    """A runner that times out (returns "") until it is given more than POWERSHELL_TIMEOUT_S.

    This is what a loaded machine looks like from inside `default_runner`: the subprocess is killed
    at the deadline and its output is lost, so a slow-but-working query is indistinguishable from a
    missing tool EXCEPT by giving it longer."""
    calls: List[float] = []

    def run(cmd: List[str], timeout: float) -> str:
        calls.append(timeout)
        return payload if timeout > hw.POWERSHELL_TIMEOUT_S else ""
    return run, calls


WIN_BUNDLE_PAYLOAD = json.dumps({
    "processor": json.loads(WIN32_PROCESSOR_SINGLE),
    "memory": json.loads(WIN32_PHYSICALMEMORY),
    "volume": {"MediaType": "4", "BusType": "17", "FileSystem": "NTFS"},
})


def test_windows_bundle_does_not_retry_when_the_fast_path_works():
    calls: List[float] = []

    def run(cmd: List[str], timeout: float) -> str:
        calls.append(timeout)
        return WIN_BUNDLE_PAYLOAD

    bundle = hw._windows_bundle(run, "C")
    assert hw._parse_win32_processor_json(bundle["processor"]).physical_cores == 6
    # One call, at the short bound: a healthy machine never pays for the retry.
    assert calls == [hw.POWERSHELL_TIMEOUT_S]


def test_windows_bundle_retries_once_at_a_longer_bound_when_the_processor_section_is_empty():
    run, calls = _timeout_then_succeed(WIN_BUNDLE_PAYLOAD)
    bundle = hw._windows_bundle(run, "C")
    assert hw._parse_win32_processor_json(bundle["processor"]).physical_cores == 6
    # Two bounds tried, in order, the second strictly longer — and the retry stops the moment an
    # exe answers, so it costs one call where the fast path costs two (powershell, then pwsh).
    assert calls == [hw.POWERSHELL_TIMEOUT_S, hw.POWERSHELL_TIMEOUT_S,
                     hw.POWERSHELL_RETRY_TIMEOUT_S]
    assert hw.POWERSHELL_RETRY_TIMEOUT_S > hw.POWERSHELL_TIMEOUT_S


def test_windows_bundle_gives_up_after_one_retry_and_still_returns_the_three_sections():
    calls: List[float] = []

    def run(cmd: List[str], timeout: float) -> str:
        calls.append(timeout)
        return ""

    bundle = hw._windows_bundle(run, "C")
    assert bundle == {"processor": "", "memory": "", "volume": ""}
    # _powershell tries powershell then pwsh, so two exes x two attempts — bounded, not a loop.
    assert len(calls) == 4


def test_the_machine_keeps_its_identity_when_the_probe_is_slow():
    """The point of the retry: a loaded machine must not report a DIFFERENT fingerprint.

    Without it, an empty processor section drops cpu.model to platform.processor()'s raw string and
    physical_cores to 0, both of which feed fingerprint() — so the tuned config saved for this
    machine would never be found again."""
    slow, _ = _timeout_then_succeed(WIN_BUNDLE_PAYLOAD)

    def healthy(cmd: List[str], timeout: float) -> str:
        return WIN_BUNDLE_PAYLOAD

    stamp = "2026-01-01T00:00:00Z"
    fast_profile = hw.detect(runner=healthy, now=stamp)
    slow_profile = hw.detect(runner=slow, now=stamp)
    assert slow_profile.cpu.physical_cores == fast_profile.cpu.physical_cores == 6
    assert slow_profile.fingerprint() == fast_profile.fingerprint()


def test_windows_drive_letter_refuses_anything_that_is_not_a_bare_letter():
    assert hw._windows_drive_letter(None) == ""
    assert hw._windows_drive_letter(r"\\server\share\models") == ""
    # On Windows a real path resolves to a letter; elsewhere splitdrive returns "". Both are fine;
    # what must never happen is something else reaching the script.
    assert re.fullmatch(r"[A-Z]?", hw._windows_drive_letter(Path.cwd()))


# =============================================================================================
# detect() — the assembly
# =============================================================================================
def test_detect_with_a_silent_world_is_a_valid_profile_with_zero_gpus(tmp_path):
    profile = hw.detect(quick=True, runner=EMPTY_RUNNER, cache_dir=tmp_path,
                        now="2026-08-21T00:00:00Z")
    assert isinstance(profile, HardwareProfile)
    assert profile.gpus == []                       # no tools == no accelerators, never a crash
    assert profile.total_vram_bytes == 0
    assert profile.primary_gpu is None
    assert profile.os_name != ""
    assert profile.detected_at == "2026-08-21T00:00:00Z"
    assert re.fullmatch(r"[0-9a-f]{12}", profile.fingerprint())
    # And it must survive the serialization contract every cache depends on.
    assert HardwareProfile.from_json(profile.to_json()).to_dict() == profile.to_dict()


def test_detect_never_consults_nvml_when_a_runner_is_injected(tmp_path, monkeypatch):
    # The gate is what makes the previous test hermetic on a developer machine with a GPU: if the
    # in-process NVML path could still run, a fake runner would not fully determine the result.
    def explode() -> list:
        raise AssertionError("NVML must not be consulted when a runner is injected")
    monkeypatch.setattr(hw, "_gpus_from_pynvml", explode)
    assert hw.detect(runner=EMPTY_RUNNER, cache_dir=tmp_path).gpus == []


def test_detect_builds_gpus_from_canned_nvidia_smi(tmp_path):
    runner = fake_runner({
        "--query-gpu=index,name": NVIDIA_SMI,
        "--query-gpu=index,compute_cap": "0, 8.6\n1, 8.6\n",
    })
    profile = hw.detect(quick=True, runner=runner, cache_dir=tmp_path)
    assert len(profile.gpus) == 2
    assert profile.total_vram_bytes == 2 * 24576 * MIB
    assert profile.primary_gpu is not None and profile.primary_gpu.index == 0
    assert all(g.compute_capability == "8.6" for g in profile.gpus)


def test_detect_keeps_vendor_indices_on_a_mixed_vendor_machine(tmp_path):
    # NVIDIA index 0 and Intel index 0 coexist on purpose: the number is what the vendor's own
    # VISIBLE_DEVICES variable means, so it must not be renumbered into a global sequence.
    runner = fake_runner({
        "--query-gpu=index,name": "0, NVIDIA GeForce RTX 4090, 24576, 24000, 550.54.14, 4, 16\n",
        "xpu-smi": XPU_SMI,
    })
    gpus = hw.detect(quick=True, runner=runner, cache_dir=tmp_path).gpus
    assert [(g.backend, g.index) for g in gpus] == [("cuda", 0), ("sycl", 0)]


def test_detect_reports_the_cache_volume_and_creates_nothing(tmp_path):
    target = tmp_path / "does" / "not" / "exist" / "fleet"
    profile = hw.detect(quick=True, runner=EMPTY_RUNNER, cache_dir=target)
    assert len(profile.storage) == 1
    assert profile.storage[0].path == str(target)
    assert profile.storage[0].total_bytes > 0        # measured from the nearest existing ancestor
    assert not target.exists()                       # detection must not lay claim to the disk


def test_detect_quick_leaves_every_measured_field_none(tmp_path):
    profile = hw.detect(quick=True, runner=EMPTY_RUNNER, cache_dir=tmp_path)
    assert profile.memory.measured_read_gbps is None
    assert profile.memory.effective_bandwidth_gbps is None
    assert profile.interconnect == hw.InterconnectInfo()
    for entry in profile.storage:
        assert entry.measured_seq_read_gbps is None


def test_detect_is_stable_where_it_promises_to_be(tmp_path):
    runner = fake_runner({"--query-gpu=index,name": NVIDIA_SMI})
    a = hw.detect(runner=runner, cache_dir=tmp_path, now="2026-01-01T00:00:00Z")
    b = hw.detect(runner=runner, cache_dir=tmp_path, now="2026-01-01T00:00:00Z")
    # The fingerprint is a cache key, so it must not move between two runs a millisecond apart.
    assert a.fingerprint() == b.fingerprint()
    # Neither may the structural parts, including the flag SET, whose serialization is sorted
    # precisely so that a re-detect produces a byte-identical section.
    assert a.to_dict()["cpu"] == b.to_dict()["cpu"]
    assert a.to_dict()["gpus"] == b.to_dict()["gpus"]
    # What DOES legitimately move is free memory and free disk — another process allocated between
    # the two calls. That is exactly why fingerprint() excludes them.
    assert a.memory.total_bytes == b.memory.total_bytes


def test_detect_survives_a_runner_that_raises(tmp_path):
    def hostile(cmd, timeout):
        raise RuntimeError("the tool exploded")
    profile = hw.detect(runner=hostile, cache_dir=tmp_path)
    assert isinstance(profile, HardwareProfile) and profile.gpus == []


def test_detect_assembles_a_whole_linux_machine(tmp_path, monkeypatch):
    """End-to-end assembly for a platform this suite will usually NOT be running on.

    The parser tests above prove each fragment; this proves the wiring — that ``detect`` on Linux
    reads ``/proc``, calls ``lscpu`` and ``dmidecode``, merges them in the right precedence order,
    and lands the values in the right fields. Without it, a mis-wired collector would be invisible
    to every developer on Windows or macOS until a Linux user hit it."""
    files = {
        "/proc/cpuinfo": PROC_CPUINFO,
        "/proc/meminfo": PROC_MEMINFO,
        "/proc/mounts": PROC_MOUNTS,
    }
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw, "_read_text", lambda path: files.get(str(path), ""))
    runner = fake_runner({
        "lscpu": LSCPU,
        "dmidecode": DMIDECODE,
        "--query-gpu=index,name": NVIDIA_SMI,
        "--query-gpu=index,compute_cap": "0, 8.6\n1, 8.6\n",
    })
    profile = hw.detect(quick=True, runner=runner, cache_dir=tmp_path, now="2026-08-21T00:00:00Z")

    assert profile.os_name == "Linux"
    # The two canned sources describe DIFFERENT CPUs on purpose, so the precedence rule is visible:
    # /proc/cpuinfo is authoritative and lscpu may only fill what it left blank.
    assert "i7-10750H" in profile.cpu.model          # /proc wins over lscpu's Ryzen name
    assert profile.cpu.l3_bytes == 12288 * 1024      # /proc's last-level cache, not lscpu's 64 MiB
    assert profile.cpu.l2_bytes == 16 * MIB          # only lscpu has a real L2, so the gap fills
    assert profile.cpu.numa_nodes == 2               # from lscpu, since /sys was not readable here
    assert profile.cpu.isa_tier == "avx512"          # flags are a UNION, not a precedence choice
    assert profile.memory.total_bytes == 65780224 * 1024
    assert profile.memory.available_bytes == 40123456 * 1024   # MemAvailable, not MemFree
    assert (profile.memory.kind, profile.memory.speed_mhz, profile.memory.channels) == \
        ("ddr5", 5600, 2)
    assert len(profile.gpus) == 2 and profile.total_vram_bytes == 2 * 24576 * MIB
    assert profile.storage and profile.storage[0].total_bytes > 0


def test_detect_assembles_a_whole_apple_silicon_machine(tmp_path, monkeypatch):
    """End-to-end assembly on macOS, including the one estimated number in the whole module."""
    monkeypatch.setattr(hw.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hw.platform, "machine", lambda: "arm64")
    runner = fake_runner({
        "sysctl hw.optional": "hw.optional.neon: 1\nhw.optional.arm.FEAT_I8MM: 1\n",
        "sysctl hw.memsize": "hw.memsize: 137438953472\n",
        "machdep.cpu.brand_string": ("machdep.cpu.brand_string: Apple M4 Max\n"
                                     "hw.physicalcpu: 16\nhw.logicalcpu: 16\n"),
        "vm_stat": VM_STAT,
        "SPDisplaysDataType": SYSTEM_PROFILER_APPLE,
        "diskutil": DISKUTIL_PLIST,
    })
    profile = hw.detect(quick=True, runner=runner, cache_dir=tmp_path)

    assert profile.os_name == "Darwin"
    assert profile.cpu.model == "Apple M4 Max"
    assert profile.cpu.physical_cores == 16 and profile.cpu.logical_cores == 16
    assert profile.cpu.isa_tier == "neon"
    assert profile.memory.total_bytes == 128 * GIB
    assert profile.memory.kind == "unified"
    # macOS publishes neither of these unprivileged, so they must stay at "unknown", not be guessed.
    assert profile.memory.speed_mhz == 0 and profile.memory.channels == 0
    gpu = profile.gpus[0]
    assert gpu.unified_memory is True
    assert gpu.vram_total_bytes == int(128 * GIB * hw.APPLE_UNIFIED_VRAM_FRACTION)
    assert "ESTIMATE" in gpu.notes
    assert profile.storage[0].kind == "nvme" and profile.storage[0].filesystem == "apfs"


def test_default_runner_swallows_a_missing_binary():
    assert hw.default_runner(["forgeloop-no-such-tool-xyz", "--version"], 1.0) == ""


def test_fleet_cache_dir_honors_forgeloop_home(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    assert hw.fleet_cache_dir() == tmp_path / "home" / "fleet"


def test_fleet_cache_dir_is_the_packages_single_cache_root(monkeypatch, tmp_path):
    """The storage probe must measure the volume the fleet ACTUALLY downloads onto.

    ``fleet_cache_dir`` decides which directory ``_detect_storage`` reports free space for, and that
    number is what the planner uses to answer "does this download fit". This test previously asserted
    ``~/.forgeloop/fleet`` unconditionally — only the Linux/fallback branch of the layout owned by
    ``forgeloop.fleet.cache.cache_root``. On Windows ``~`` and ``%LOCALAPPDATA%`` are routinely on
    different drives, so a hard-coded rule here would report the free space of a volume the fleet
    never writes to."""
    from forgeloop.fleet import cache as fcache

    monkeypatch.delenv("FORGELOOP_HOME", raising=False)
    assert hw.fleet_cache_dir() == fcache.cache_root()
    assert hw.fleet_cache_dir().name == "fleet"

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    monkeypatch.setattr(fcache.platform, "system", lambda: "Windows")
    assert hw.fleet_cache_dir() == tmp_path / "AppData" / "Local" / "forgeloop" / "fleet"


# =============================================================================================
# Benchmarks — termination and honesty, never magnitude
# =============================================================================================
def _float_or_none(value) -> bool:
    return value is None or (isinstance(value, float) and value > 0.0)


def test_ram_bandwidth_terminates_on_a_tiny_budget():
    read, copy = bw.measure_ram_bandwidth(budget_s=0.02, size_bytes=1 * MIB)
    assert _float_or_none(read) and _float_or_none(copy)


def test_ram_backend_and_note_agree_and_the_note_says_floor():
    backend = bw.ram_backend()
    assert backend in ("numpy", "python")
    note = bw.ram_bandwidth_note(backend)
    assert "FLOOR" in note
    assert "never an absolute figure" in note
    # The stdlib backend must always be exercisable, whatever this machine has installed.
    read, copy = bw._measure_ram_python(0.02, 1 * MIB)
    assert _float_or_none(read) and _float_or_none(copy)


def test_disk_read_terminates_and_cleans_up_after_itself(tmp_path):
    seq, rand = bw.measure_disk_read(tmp_path, budget_s=0.02, size_bytes=1 * MIB)
    assert _float_or_none(seq) and _float_or_none(rand)
    assert list(tmp_path.iterdir()) == []           # the probe file is removed in a finally


def test_disk_read_refuses_when_free_space_is_tight(tmp_path, monkeypatch):
    import shutil as _shutil

    class _Usage:
        total, used, free = 10 * MIB, 9 * MIB, 1 * MIB

    monkeypatch.setattr(bw.shutil, "disk_usage", lambda path: _Usage)
    assert bw.measure_disk_read(tmp_path, budget_s=0.02, size_bytes=1 * MIB) == (None, None)
    assert _shutil.disk_usage  # (kept to make the monkeypatch target explicit)


def test_disk_read_is_none_when_no_directory_can_be_resolved(tmp_path, monkeypatch):
    monkeypatch.setattr(bw, "existing_dir", lambda path: None)
    assert bw.measure_disk_read(tmp_path, budget_s=0.02, size_bytes=1 * MIB) == (None, None)


def test_existing_dir_walks_up_to_something_real(tmp_path):
    deep = tmp_path / "a" / "b" / "c"
    assert bw.existing_dir(deep) == tmp_path
    probe = tmp_path / "file.bin"
    probe.write_bytes(b"x")
    assert bw.existing_dir(probe) == tmp_path


NVLINK_STATUS = """GPU 0: NVIDIA GeForce RTX 3090 (UUID: GPU-aaaa)
\t Link 0: 14.062 GB/s
\t Link 1: 14.062 GB/s
\t Link 2: 14.062 GB/s
\t Link 3: 14.062 GB/s
GPU 1: NVIDIA GeForce RTX 3090 (UUID: GPU-bbbb)
\t Link 0: 14.062 GB/s
\t Link 1: 14.062 GB/s
"""


def test_nvlink_status_sums_the_first_gpus_links_only():
    assert bw.parse_nvlink_status(NVLINK_STATUS) == pytest.approx(56.248)


@pytest.mark.parametrize("text", [
    "", "nvidia-smi: command not found\n",
    "GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-cccc)\n\t Link 0: <unknown>\n",
    "Neither NVML nor the driver reports NVLink\n",
])
def test_nvlink_status_none_when_nothing_reports_a_rate(text):
    assert bw.parse_nvlink_status(text) is None


def test_measure_pcie_never_invents_host_device_bandwidth():
    # No tool on earth reports h2d/d2h without CUDA, so those stay None even WITH NVLink present.
    link = bw.measure_pcie(runner=fake_runner({"nvlink": NVLINK_STATUS}))
    assert link.h2d_gbps is None and link.d2h_gbps is None
    assert link.p2p_gbps == pytest.approx(56.248)
    silent = bw.measure_pcie(runner=EMPTY_RUNNER)
    assert (silent.h2d_gbps, silent.d2h_gbps, silent.p2p_gbps) == (None, None, None)


def test_detect_not_quick_fills_measured_fields_or_honest_nones(tmp_path):
    profile = hw.detect(quick=False, runner=EMPTY_RUNNER, cache_dir=tmp_path)
    assert _float_or_none(profile.memory.measured_read_gbps)
    assert _float_or_none(profile.memory.measured_copy_gbps)
    if profile.memory.measured_read_gbps is not None:
        # A measured number must never travel without its provenance caveat.
        assert "FLOOR" in profile.memory.notes
    for entry in profile.storage:
        assert _float_or_none(entry.measured_seq_read_gbps)
        assert _float_or_none(entry.measured_rand_read_gbps)


# =============================================================================================
# The fixture corpus — the shared input to every later phase's tests
# =============================================================================================
def test_every_fixture_is_present_and_named():
    on_disk = sorted(p.stem for p in FIXTURE_DIR.glob("*.json"))
    assert on_disk == sorted(FIXTURE_NAMES)
    assert (FIXTURE_DIR / "README.md").exists()


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_fixture_round_trips_through_the_contract(name):
    text = (FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8")
    profile = HardwareProfile.from_json(text)
    assert HardwareProfile.from_json(profile.to_json()).to_dict() == profile.to_dict()


def test_fixture_fingerprints_are_all_distinct():
    # They are cache keys. A collision inside the corpus would let one machine's cached benchmark
    # silently answer another machine's lookup.
    fingerprints = {}
    for name in FIXTURE_NAMES:
        profile = HardwareProfile.from_json((FIXTURE_DIR / f"{name}.json").read_text("utf-8"))
        fp = profile.fingerprint()
        assert fp not in fingerprints, f"{name} collides with {fingerprints.get(fp)}"
        fingerprints[fp] = name
    assert len(fingerprints) == len(FIXTURE_NAMES)


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_fixture_quantities_are_internally_consistent(name):
    profile = HardwareProfile.from_json((FIXTURE_DIR / f"{name}.json").read_text("utf-8"))
    assert profile.memory.available_bytes <= profile.memory.total_bytes
    assert profile.cpu.logical_cores >= profile.cpu.physical_cores >= 1
    for gpu in profile.gpus:
        assert gpu.vram_available_bytes <= gpu.vram_total_bytes
    for entry in profile.storage:
        assert 0 < entry.free_bytes <= entry.total_bytes
    assert profile.detected_at.endswith("Z")


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_fixture_measurements_carry_their_provenance(name):
    profile = HardwareProfile.from_json((FIXTURE_DIR / f"{name}.json").read_text("utf-8"))
    if profile.memory.measured_read_gbps is not None or profile.memory.measured_copy_gbps is not None:
        assert "FLOOR" in profile.memory.notes
    for gpu in profile.gpus:
        if gpu.unified_memory and gpu.vram_total_bytes:
            assert "ESTIMATE" in gpu.notes


def test_the_corpus_covers_the_shapes_later_phases_must_handle():
    profiles = {name: HardwareProfile.from_json((FIXTURE_DIR / f"{name}.json").read_text("utf-8"))
                for name in FIXTURE_NAMES}
    gpu_counts = sorted(len(p.gpus) for p in profiles.values())
    assert gpu_counts == [0, 1, 1, 1, 1, 2]                  # cpu-only, four single, one dual
    assert sum(1 for p in profiles.values()
               if any(g.unified_memory for g in p.gpus)) == 1
    assert {p.os_name for p in profiles.values()} == {"Windows", "Linux", "Darwin"}
    assert {p.cpu.isa_tier for p in profiles.values()} == {"avx2", "avx512", "amx", "neon"}
    assert {e.kind for p in profiles.values() for e in p.storage} == {"nvme", "ssd"}
    assert profiles["cpu-only-256gb"].total_vram_bytes == 0
    assert profiles["dual-rtx3090-48gb"].total_vram_bytes == 48 * GIB
    assert profiles["dual-rtx3090-48gb"].interconnect.p2p_gbps == pytest.approx(56.25)
    assert profiles["m4-max-128gb-unified"].memory.kind == "unified"
