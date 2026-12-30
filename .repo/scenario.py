from evidence import run

PATHS = ("kernel/",)
NODE = False
WORKLOAD = "Assemble the Multiboot kernel, including NASM startup"
SCENE = None


def install():
    run("sudo", "apt-get", "update", "-qq")
    run("sudo", "apt-get", "install", "-y", "nasm")


def prepare(root):
    return ["nasm", "-f", "bin", "-I", "kernel/", '-DVERSION="test"', "-o", "kernel.bin", "kernel/token0.asm"]
