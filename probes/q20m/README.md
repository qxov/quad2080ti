# `q20m` - the draft layer's expert unpack, at 1 / 8 / 16 threads, byte for byte

`mtp_experts.hpp` unpacks Strata's `mtp/rt/experts.bin` - 512 Q2_0 blobs, 707 788 800 bytes - into the three Q4_0
buffers the draft layer places on the cards: 471 859 200 bytes each of gate, up and down, 1.42 GiB written. It was one
thread reading one stream; `FNX_MTP_THREADS` deals the experts out to several. The question this gate answers is the
only one that matters before using that: **are the bytes the same?**

It links the engine's own unpack (`engine/src/split/src/mtp_experts.hpp`, the exact code `model.cpp` calls) and runs it
over the real file at 1, 8 and 16 threads. Each run's three buffers are hashed with MD5 (the hash is checked against
RFC 1321's own vectors before it is trusted) and compared against the first run byte for byte. A difference is named
exactly: which buffer, how many bytes, the first offset in hex, which expert and row and Q4_0 block that offset is, and
the surrounding 32 bytes of both runs with the differing byte marked `*`.

Why the answer should be yes: an expert's rows come from its own blob and land at `[expert][row]` of each buffer, so the
thread ranges touch disjoint bytes, and both paths call the same `mtp_q2_row()`. The gate exists because that argument
is cheap to be wrong about, and a draft layer with one byte moved is a model that answers differently.

## Build and run

```sh
cd probes/q20m && bash build.sh          # host code only: this TU + the header, no CUDA, no card
nice -n 19 ./q20m                        # the real file, threads 1, 8, 16
nice -n 19 ./q20m <path>/experts.bin --threads 1,2,4,8,16,32
nice -n 19 ./q20m --no-warm              # measure the cold page cache too (the first run pays for the read)
```

It holds two runs' buffers at a time (2.8 GiB) plus 32 MiB of read-ahead, so it wants a few GiB of RAM free and no card.
The default pre-reads the file once, not counted in any run, so the measured runs see the same warm page cache; without
it, the first run also pays for the disk.

## What it said on this box (2026-12-16, 56 threads, the file already in the page cache)

```
MTP mode: file=/home/akuksov/projects/quad2080ti/tirex999/Strata-data/mtp/rt/experts.bin bytes=707788800 (want 707788800 for 512 experts x 1382400) geom H=2560 F=640 NE=512 md5 self-test=ok
MTP pre-read (not part of any measured run): 707788800 bytes in 181 ms (3.64 GiB/s)
MTP threads=1   gate=a95dda1365c0914241ba7fc09d80dd5f up=bdf417eba78ec7b8203fc6f76f6c1430 down=1812c712a295703a68c4a83287e42c74  5181.4 ms  0.13 GiB/s of file  (every later run is compared against this one)
MTP threads=8   gate=a95dda1365c0914241ba7fc09d80dd5f up=bdf417eba78ec7b8203fc6f76f6c1430 down=1812c712a295703a68c4a83287e42c74  1504.8 ms  0.44 GiB/s of file  x3.44 against threads=1
MTP threads=16  gate=a95dda1365c0914241ba7fc09d80dd5f up=bdf417eba78ec7b8203fc6f76f6c1430 down=1812c712a295703a68c4a83287e42c74  1377.8 ms  0.48 GiB/s of file  x3.76 against threads=1
MTP compare threads=1 vs 8: byte-identical
MTP compare threads=1 vs 16: byte-identical
MTP mode: cases=3 byte-identical=2 hashes-equal=1
```

The three hashes are equal in all three columns, every comparison line says `byte-identical`, and the exit code is 0.
The unpack goes from 5.2 s (one thread, what every load of this line has done) to 1.4 s at 8 threads and stops paying
after that: 512 experts over 16 threads is 32 each, and the row conversion, not the read, is what is left.
The hashes are what a load's `fnx: T 09 mtp.parse` line can be read against: that line says the same unpack's ms and
thread count inside the engine.

## What this does not cover

It proves the unpack's bytes, not that the engine reads the same file at the same moment, and it never places anything
on a card. Inside the engine the buffers are the same ones `load_mtp_card` slices per card, and that slicing is
`q20c`'s business, not this tool's.
