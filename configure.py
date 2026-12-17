#!/usr/bin/env nix-shell
#!nix-shell -i python3 -p python3 python3Packages.questionary python3Packages.rich

"""
Interactive TUI for configuring and building the allocator project.
Presents CMake options via questionary, runs cmake + make, and shows
a progress bar during build. On failure, displays captured output.
"""

import os
import sys
import subprocess
import threading
import time
import questionary
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.text import Text

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
console = Console()

# ── CMake option definitions ──────────────────────────────────────────────

BOOL_OPTIONS = [
    ("AUTOVECTORIZE",         "Allow the compiler to autovectorize",                      False),
    ("SCAN_STATIC_PARTITION", "Static per-thread slice partitioning in Scan::next()",     False),
    ("ORIGINAL_GROUPLOOKUP",  "Use original single-pass GroupLookup (no prefetch split)", False),
    ("NUMA_ALLOC",            "Replicate base-table columns per NUMA region (4x copy)",   False),
    ("NUMA_SHARD",            "Shard base-table columns across NUMA regions",             False),
    ("THREAD_PIN_PACKED",     "Pack threads per socket (vs spread round-robin)",           False),
    ("NUMA_DEBUG",            "NUMA placement verification (move_pages)",                  False),
    ("VW_USE_CRC32",          "Use CRC32 hashing for VectorWise (default: MurMurHash)",   False),
    ("VECTORWISE_BRANCHING",  "Use branching vectorwise primitives",                       False),
    ("AVX512EXPERIMENTS",     "Enable AVX512 experiment targets",                          False),
    ("HARDWARE_BENCHMARKS",   "Enable hardware benchmark targets",                         False),
    ("NO_HUGE_PAGES",         "Disable huge pages for malloc_huge",                        False),
    ("HUGE_2MB_MALLOC_HUGE",  "Use 2MB hugetlb pages for malloc_huge",                    False),
    ("VW_SIMD_SEL",           "AVX-512 selection kernels (int32/int64/Date)",              False),
    ("VW_SIMD_SEL_CHAR",      "AVX-512BW Char<N> == constant selection kernel",            False),
    ("VW_SIMD_HASH",          "AVX-512 MurmurHash64A hashing kernels",                     False),
    ("VW_JOIN_PREFETCH",      "Software prefetch in VectorWise hash join probes",          False),
    ("VW_JOIN_TWOPHASE",      "Two-phase (group prefetch) hash join probe",                False),
    ("VW_JOIN_SIMD",          "AVX-512 hash join probes by default",                       False),
    ("VW_NEW_JOIN",           "Real/maybe-list hash join probe (andrew_pseudocode.md)",   False),
    ("VW_JOIN_SEMI",          "Existence-only hash probe (Hashset::contains) for semi()",  False),
    ("VW_JOIN_SEMI_BITMAP",   "Semi joins through a build-key bitmap <= L2 (needs DISPATCH)", False),
    ("VW_JOIN_BLOOM",         "VectorWise-owned Bloom filter in front of join probes",    False),
    ("VW_JOIN_FUSED_PROBE",   "Fuse probe hashing into the VW join (VW_JOIN_BLOOM/NEW_JOIN)", False),
    ("VW_GROUP_BATCH_CREATE", "HashGroup: batched group creation in pre-aggregation",      False),
    ("VW_GROUP_GLOBAL_DIRECT","HashGroup: one-pass find-or-create in the global phase",    False),
    ("VW_GROUP_NO_CONCAT",    "HashGroup: single dense key used in place, no packing",     False),
    ("VW_SPILL_WORD_COPY",    "HashGroup: inline word copy of spilled rows",               False),
    ("VW_AGGR_FUSED",         "HashGroup: all int64 SUM/COUNT aggregates in one pass",     False),
    ("VW_GROUP_DISPATCH",     "HashGroup: plan-resolved specialized code paths",           False),
    ("VW_GROUP_RUN_HEADS",    "HashGroup: branch-free run-head lookup (needs VW_GROUP_DISPATCH)", False),
    ("VW_JOIN_ALIGN_FIELDS",  "Align hash join entry fields to their natural alignment",  False),
    ("VW_JOIN_SLIM_HEADER",   "Hash join entries skip EntryHeader::group (VW_GROUP_AGGR)", False),
    ("VW_Q9_FIELD_ORDER",     "TPC-H Q9: ps_supplycost before n_name in partsupp join",    False),
    ("VW_CRC32_FAST",         "Bit-identical CRC32Hash speedups (needs VW_USE_CRC32)",     False),
    ("VW_CRC32_VPCLMUL",      "CRC32Hash with VPCLMULQDQ, 8 keys/zmm (needs VW_USE_CRC32)", False),
    ("HUGE_1GB_MALLOC_HUGE",  "Use 1GB huge pages for malloc_huge",                       False),
    ("HUGE_1GB_MALLOC_NUMA",  "Use 1GB huge pages for malloc_numa",                       False),
    ("WARM_PAGES",            "Touch all relation pages before measurement",               False),
    ("INTERLEAVE_HT",         "Interleave hash table pages across NUMA nodes",             False),
    ("HYPER_FLOAT",           "Let TBB hyper-engine threads float (no pinning)",           False),
]

# VW_SIMD_SEL gathered-input (selsel) kernels
VW_SIMD_SEL_GATHER_CHOICES = ["scalar", "scalarload", "hwgather"]
# VW_SIMD_SEL contiguous kernels: compress form and unroll
VW_SIMD_SEL_COMPRESS_CHOICES = ["reg", "mem"]
VW_SIMD_SEL_UNROLL_CHOICES = ["1", "2"]
VW_SIMD_SEL_WIDTH_CHOICES = ["512", "256"]
# hash join entry stride alignment in bytes
VW_JOIN_ENTRY_PAD_CHOICES = ["8", "16", "32", "64"]

TARGET_ARCH_CHOICES = [
    "native",
    "skylake-x",
    "icelake",
    "sapphirerapids",
    "neoverse-n1",
    "neoverse-v1",
    "neoverse-v2",
    "ampere-altra",
    "armv8.2-generic",
    "armv9-generic",
]

BUILD_TYPES = ["Release", "RelWithDebInfo", "Debug"]

# ── Machine topology presets ──────────────────────────────────────────────
# Each entry: (SOCKETS_COUNT, CORES_PER_SOCKET, SMT_PER_CORE, CPU_LAYOUT_CONTIGUOUS, TARGET_ARCH, NUM_REGIONS)

MACHINE_PRESETS = {
    "dubliner":  (4, 22, 2, False, "native", 4),          # 4-socket Xeon, interleaved
    "roquefort": (1, 24, 2, True, "native", 4),            # 1-socket AMD EPYC 7443P (Zen3), 4 CCDs
    "manchego":  (2, 8, 2, False, "sapphirerapids", 2),    # 2-socket Xeon Silver 4509Y (SPR)
    "burrata":   (1, 128, 1, False, "neoverse-n1", 1),     # 1-socket ARM Neoverse-N1
    "kafir":     (8, 24, 2, True, "skylake-x", 8),         # 8-node Skylake-SP, contiguous
    "rpi5":      (1, 4, 1, False, "cortex-a76", 1),        # Raspberry Pi 5 (BCM2712, 4x Cortex-A76)
    "custom":    None,  # user sets values manually
}

# ── Preset configurations ─────────────────────────────────────────────────

PRESETS = { # untested
    "ARM baseline": {
        "COMPILER": "clang",
        "TARGET_ARCH": "neoverse-n1",
        "SCAN_STATIC_PARTITION": True,
    },
    "ARM optimized": {
        "COMPILER": "clang",
        "TARGET_ARCH": "neoverse-n1",
        "SCAN_STATIC_PARTITION": True,
        "NUMA_ALLOC": True,
    },
    "x86 baseline": {
        "TARGET_ARCH": "native",
    },
    "x86 skylake AVX512": {
        "TARGET_ARCH": "skylake-x",
        "AVX512EXPERIMENTS": True,
    },
    "x86 NUMA shard": {
        "TARGET_ARCH": "native",
        "NUMA_SHARD": True,
    },
    "Custom": None,
}

# ── Validation ────────────────────────────────────────────────────────────

def validate_options(opts):
    errors = []
    if opts.get("NUMA_ALLOC") and opts.get("NUMA_SHARD"):
        errors.append("NUMA_ALLOC and NUMA_SHARD are mutually exclusive.")
    if opts.get("SCAN_STATIC_PARTITION") and opts.get("NUMA_SHARD"):
        errors.append("SCAN_STATIC_PARTITION and NUMA_SHARD are mutually exclusive.")
    return errors

# ── Interactive configuration ─────────────────────────────────────────────

def configure():
    console.print(Panel("[bold]Allocator Build Configuration[/bold]", style="cyan"))

    # Preset selection
    preset_name = questionary.select(
        "Select a configuration preset:",
        choices=list(PRESETS.keys()),
        default="Custom",
    ).ask()
    if preset_name is None:
        sys.exit(1)

    preset = PRESETS[preset_name]

    # Start with defaults
    opts = {name: default for name, _, default in BOOL_OPTIONS}
    opts["COMPILER"] = "gcc"
    opts["COMPILER_VERSION"] = "new"
    opts["TARGET_ARCH"] = "native"
    opts["TARGET_MACHINE"] = "custom"
    opts["SOCKETS_COUNT"] = "4"
    opts["CORES_PER_SOCKET"] = "22"
    opts["SMT_PER_CORE"] = "2"
    opts["NUM_REGIONS"] = "0"  # 0 = auto (defaults to SOCKETS_COUNT)
    opts["CPU_LAYOUT_CONTIGUOUS"] = False
    opts["BUILD_TYPE"] = "Release"
    opts["DATADIR"] = ""
    opts["BUILD_DIR"] = "build"
    opts["JOBS"] = str(os.cpu_count() or 4)
    opts["VW_SIMD_SEL_GATHER"] = "scalar"
    opts["VW_SIMD_SEL_COMPRESS"] = "reg"
    opts["VW_SIMD_SEL_UNROLL"] = "1"
    opts["VW_SIMD_SEL_WIDTH"] = "512"
    opts["VW_JOIN_ENTRY_PAD"] = "8"

    # Apply preset
    if preset is not None:
        for k, v in preset.items():
            opts[k] = v

    if preset_name == "Custom" or questionary.confirm(
        "Customize options further?", default=False
    ).ask():
        # Machine topology (sets TARGET_ARCH default)
        machine_name = questionary.select(
            "Machine topology preset:",
            choices=list(MACHINE_PRESETS.keys()),
            default=opts["TARGET_MACHINE"],
        ).ask()
        if machine_name is None:
            sys.exit(1)
        opts["TARGET_MACHINE"] = machine_name
        mp = MACHINE_PRESETS[machine_name]
        if mp is not None:
            opts["SOCKETS_COUNT"] = str(mp[0])
            opts["CORES_PER_SOCKET"] = str(mp[1])
            opts["SMT_PER_CORE"] = str(mp[2])
            opts["CPU_LAYOUT_CONTIGUOUS"] = mp[3]
            opts["TARGET_ARCH"] = mp[4]
            opts["NUM_REGIONS"] = str(mp[5])
        else:
            opts["SOCKETS_COUNT"] = questionary.text(
                "Sockets / chiplets / memory domains:", default=opts["SOCKETS_COUNT"]).ask()
            opts["CORES_PER_SOCKET"] = questionary.text(
                "Cores per socket / chiplet:", default=opts["CORES_PER_SOCKET"]).ask()
            opts["SMT_PER_CORE"] = questionary.text(
                "Hardware threads per core (SMT):", default=opts["SMT_PER_CORE"]).ask()
            opts["NUM_REGIONS"] = questionary.text(
                "Sharding regions (0 = auto from sockets):", default=opts["NUM_REGIONS"]).ask()
            opts["CPU_LAYOUT_CONTIGUOUS"] = questionary.confirm(
                "Contiguous CPU numbering per node? (vs interleaved)", default=False).ask()

        # Target architecture (default from machine preset, overridable)
        opts["TARGET_ARCH"] = questionary.select(
            "Target architecture:",
            choices=TARGET_ARCH_CHOICES,
            default=opts["TARGET_ARCH"],
        ).ask()
        if opts["TARGET_ARCH"] is None:
            sys.exit(1)

        # Build type
        opts["BUILD_TYPE"] = questionary.select(
            "Build type:",
            choices=BUILD_TYPES,
            default=opts["BUILD_TYPE"],
        ).ask()
        if opts["BUILD_TYPE"] is None:
            sys.exit(1)

        # Compiler selection
        opts["COMPILER"] = questionary.select(
            "Compiler family:",
            choices=["gcc", "clang"],
            default=opts["COMPILER"],
        ).ask()
        if opts["COMPILER"] is None:
            sys.exit(1)
        opts["COMPILER_VERSION"] = questionary.select(
            "Compiler version:",
            choices=["new", "old"],
            default=opts["COMPILER_VERSION"],
        ).ask()
        if opts["COMPILER_VERSION"] is None:
            sys.exit(1)

        # Optimization options
        compiler_opts = questionary.checkbox(
            "Optimization options (space to toggle):",
            choices=[
                questionary.Choice(f"{name}: {desc}", value=name, checked=opts.get(name, default))
                for name, desc, default in BOOL_OPTIONS[:3]
            ],
        ).ask()
        if compiler_opts is None:
            sys.exit(1)
        for name, _, _ in BOOL_OPTIONS[:3]:
            opts[name] = name in compiler_opts

        # NUMA group
        numa_opts = questionary.checkbox(
            "NUMA options (space to toggle):",
            choices=[
                questionary.Choice(f"{name}: {desc}", value=name, checked=opts.get(name, default))
                for name, desc, default in BOOL_OPTIONS[3:]
            ],
        ).ask()
        if numa_opts is None:
            sys.exit(1)
        for name, _, _ in BOOL_OPTIONS[3:]:
            opts[name] = name in feature_opts

        if opts.get("VW_SIMD_SEL"):
            opts["VW_SIMD_SEL_GATHER"] = questionary.select(
                "VW_SIMD_SEL gathered-input (selsel) kernels:",
                choices=VW_SIMD_SEL_GATHER_CHOICES,
                default=opts["VW_SIMD_SEL_GATHER"],
            ).ask()
            if opts["VW_SIMD_SEL_GATHER"] is None:
                sys.exit(1)
            for key, label, choices in (
                ("VW_SIMD_SEL_COMPRESS", "VW_SIMD_SEL compress form:", VW_SIMD_SEL_COMPRESS_CHOICES),
                ("VW_SIMD_SEL_UNROLL", "VW_SIMD_SEL contiguous unroll:", VW_SIMD_SEL_UNROLL_CHOICES),
                ("VW_SIMD_SEL_WIDTH", "VW_SIMD_SEL contiguous vector width:", VW_SIMD_SEL_WIDTH_CHOICES),
            ):
                opts[key] = questionary.select(label, choices=choices, default=opts[key]).ask()
                if opts[key] is None:
                    sys.exit(1)

        opts["VW_JOIN_ENTRY_PAD"] = questionary.select(
            "Hash join entry stride alignment (bytes):",
            choices=VW_JOIN_ENTRY_PAD_CHOICES,
            default=opts["VW_JOIN_ENTRY_PAD"],
        ).ask()
        if opts["VW_JOIN_ENTRY_PAD"] is None:
            sys.exit(1)

        # Data directory
        datadir = questionary.text(
            "Data directory (DATADIR, leave empty for default):",
            default=opts["DATADIR"],
        ).ask()
        if datadir is not None:
            opts["DATADIR"] = datadir

        # Build directory
        opts["BUILD_DIR"] = questionary.text(
            "Build directory (relative to project root):",
            default=opts["BUILD_DIR"],
        ).ask()
        if opts["BUILD_DIR"] is None:
            sys.exit(1)

        # Parallel jobs
        opts["JOBS"] = questionary.text(
            "Parallel build jobs (-j):",
            default=opts["JOBS"],
        ).ask()
        if opts["JOBS"] is None:
            sys.exit(1)

    # Validate
    errors = validate_options(opts)
    if errors:
        for e in errors:
            console.print(f"[red bold]Error:[/red bold] {e}")
        sys.exit(1)

    return opts


def build_cmake_args(opts):
    args = [f"-DCMAKE_BUILD_TYPE={opts['BUILD_TYPE']}"]
    args.append(f"-DCOMPILER={opts['COMPILER']}")
    args.append(f"-DCOMPILER_VERSION={opts['COMPILER_VERSION']}")
    args.append(f"-DTARGET_ARCH={opts['TARGET_ARCH']}")
    args.append(f"-DTARGET_MACHINE={opts['TARGET_MACHINE']}")
    if opts["TARGET_MACHINE"] == "custom":
        args.append(f"-DSOCKETS_COUNT={opts['SOCKETS_COUNT']}")
        args.append(f"-DCORES_PER_SOCKET={opts['CORES_PER_SOCKET']}")
        args.append(f"-DSMT_PER_CORE={opts['SMT_PER_CORE']}")
        args.append(f"-DNUM_REGIONS={opts['NUM_REGIONS']}")
        val = "ON" if opts.get("CPU_LAYOUT_CONTIGUOUS", False) else "OFF"
        args.append(f"-DCPU_LAYOUT_CONTIGUOUS={val}")
    if opts["DATADIR"]:
        args.append(f"-DDATADIR={opts['DATADIR']}")
    for name, _, _ in BOOL_OPTIONS:
        val = "ON" if opts.get(name, False) else "OFF"
        args.append(f"-D{name}={val}")
    args.append(f"-DVW_SIMD_SEL_GATHER={opts.get('VW_SIMD_SEL_GATHER', 'scalar')}")
    args.append(f"-DVW_SIMD_SEL_COMPRESS={opts.get('VW_SIMD_SEL_COMPRESS', 'reg')}")
    args.append(f"-DVW_SIMD_SEL_UNROLL={opts.get('VW_SIMD_SEL_UNROLL', '1')}")
    args.append(f"-DVW_SIMD_SEL_WIDTH={opts.get('VW_SIMD_SEL_WIDTH', '512')}")
    args.append(f"-DVW_JOIN_ENTRY_PAD={opts.get('VW_JOIN_ENTRY_PAD', '8')}")
    return args

# ── Build execution ───────────────────────────────────────────────────────

def run_build(build_dir, cmake_args, jobs):
    abs_build = os.path.join(PROJECT_DIR, build_dir)
    os.makedirs(abs_build, exist_ok=True)

    # Show configuration summary
    summary = Text()
    summary.append("Build directory: ", style="bold")
    summary.append(f"{abs_build}\n")
    summary.append("CMake args:\n", style="bold")
    for arg in cmake_args:
        summary.append(f"  {arg}\n", style="dim")
    console.print(Panel(summary, title="Configuration Summary", style="green"))

    if not questionary.confirm("Proceed with build?", default=True).ask():
        console.print("[yellow]Build cancelled.[/yellow]")
        sys.exit(0)

    # ── CMake configure ──
    console.print("\n[bold cyan]Running cmake...[/bold cyan]")
    cmake_cmd = ["cmake"] + cmake_args + [PROJECT_DIR]
    result = subprocess.run(
        cmake_cmd,
        cwd=abs_build,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        console.print("[red bold]CMake configuration failed![/red bold]")
        console.print(Panel(result.stdout + result.stderr, title="CMake Output", style="red"))
        sys.exit(1)
    console.print("[green]CMake configuration successful.[/green]")

    # ── Make build with progress ──
    console.print(f"\n[bold cyan]Building with make -j{jobs}...[/bold cyan]")

    proc = subprocess.Popen(
        ["make", f"-j{jobs}"],
        cwd=abs_build,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    output_lines = []
    build_done = threading.Event()
    target_count = [0, 0]  # [current, total]

    def read_output():
        for line in proc.stdout:
            output_lines.append(line)
            # Parse make progress: [  5%] Building CXX ...
            if line.startswith("["):
                try:
                    pct = line.split("]")[0].strip("[ %")
                    target_count[0] = int(pct)
                    target_count[1] = 100
                except (ValueError, IndexError):
                    pass
        build_done.set()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Building...", total=100)
        while not build_done.is_set():
            progress.update(task, completed=target_count[0])
            time.sleep(0.1)
        progress.update(task, completed=100)

    proc.wait()
    reader.join()

    if proc.returncode != 0:
        console.print("[red bold]Build failed![/red bold]")
        # Show last 50 lines of output for context
        fail_output = "".join(output_lines[-50:])
        console.print(Panel(fail_output, title="Build Output (last 50 lines)", style="red"))

        # Save full output
        log_path = os.path.join(abs_build, "build_error.log")
        with open(log_path, "w") as f:
            f.writelines(output_lines)
        console.print(f"[dim]Full build log saved to: {log_path}[/dim]")
        sys.exit(1)

    console.print("[green bold]Build successful![/green bold]")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    try:
        opts = configure()
        cmake_args = build_cmake_args(opts)
        run_build(opts["BUILD_DIR"], cmake_args, opts["JOBS"])
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/yellow]")
        sys.exit(1)

if __name__ == "__main__":
    main()
