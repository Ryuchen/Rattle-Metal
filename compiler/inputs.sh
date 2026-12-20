#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Adapted from rattle/bootstrap/steps.sh for Darwin's Bash 3 and BSD utilities.
set -euo pipefail
root=$PWD
upstream=$root/.local/rattle
export X86_MODEL=$upstream/x86-model PATH=$root/.local:$PATH
mkdir -p .build/bootstrap
cd .build/bootstrap
for folder in antt bazel compiler library logic bootstrap third_party; do
  ln -sfn "$upstream/rattle/$folder" "$folder"
done

sed -E '
  s/declare -A seen/seen=" "/
  s/seen\[\$1\]=yes/seen+="\$1 "/
  s/\[ "\$\{seen\[\$dependency\]:-\}" \]/[[ "$seen" = *" $dependency "* ]]/
  s/sha256sum --check --status/sha256sum -c - > \/dev\/null/
  s/sed -Ei /sed -E -i "" /
  s/\\bX86/[[:<:]]X86/
  s|find -L "\$folder/src" -name .\*\.antt. -printf .%P\\n.|cd "$folder/src" \&\& find -L . -name "*.antt" -print \| cut -c3-|
' bootstrap/steps.sh > steps.sh
source steps.sh
generate_sources
crates compiler/cli/bootstrap > crates
while read -r crate; do
  entry=$(root "$crate")
  test -f "$entry"
  printf "%s %s" "$(name "$crate")" "$entry"
  for dependency in $(dependencies "$crate"); do
    printf " %s" "$(name "$dependency")"
  done
  printf '\n'
done < crates > bootstrap.crates
awk 'NR == 1 && $1 != "core" { exit 1 }
     seen[$1]++ { exit 1 }
     { for (i=3; i<=NF; i++) if (!seen[$i]) exit 1 }
     END { if ($1 != "bootstrap") exit 1; print NR, "bootstrap crates" }' bootstrap.crates
