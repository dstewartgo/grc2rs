# The changes to Ferrite

`ferrite-0.9.13-fgtext.patch` adds the experimental `fgtext` build to [Ferrite](https://github.com/FerriteFW/ferrite): the
Text modes screen (MENU 0 3 9) and its plugins. It applies to commit `8062af0c` (version 0.9.13).

```sh
# this repo and Ferrite's side by side
git clone https://github.com/FerriteFW/ferrite && cd ferrite
git checkout -b fgtext 8062af0c
git apply ../grc2rs/ferrite/ferrite-0.9.13-fgtext.patch
cargo test -p ferrite-flowgraph
tools/mkbtf.sh tx fgtext
```

What it does is in `crates/ferrite-flowgraph/README.md` once applied.

- **An unofficial build**, unsigned, tried on one radio (hardware rev 1). Back the radio up first; you flash it at your
  own risk. Please don't report its bugs to Ferrite.
- **No SSTV or ACARS** in this build: their RAM is used here.
- The build that was tried on the radio also had some unused code from an earlier experiment, playing a flowgraph on the
  speaker. The patch leaves it out; its image is 88 bytes smaller and has been built and checked on the PC, not flashed.

Ferrite is Copyright 2026 Alex Harvey (https://ferritefw.dev), under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0); so is this patch.
