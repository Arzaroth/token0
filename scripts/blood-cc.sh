#!/bin/sh
exec clang --ld-path=ld.bfd "$@"
