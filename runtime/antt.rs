// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0
// Project setup adapted from compiler/antt-facade/tests/libraries.rs.
use antt_facade::{Files, Module, Path, Project, Term};
use std::ffi::{CStr, c_char};
use std::ptr;

mod facade {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/facade.rs"));
}

fn path(name: &str) -> Path {
    let mut path = Path::default();
    path.push(name);
    path
}

/// # Safety
/// Inputs are live NUL-terminated strings. Output is writable for capacity bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rattle_antt_compute(
    cache: *const c_char,
    prelude: *const c_char,
    expression: *const c_char,
    output: *mut u8,
    capacity: usize,
) -> usize {
    if cache.is_null() || prelude.is_null() || expression.is_null() || output.is_null() {
        return usize::MAX;
    }
    let [Ok(cache), Ok(prelude), Ok(expression)] =
        [cache, prelude, expression].map(|p| unsafe { CStr::from_ptr(p) }.to_str())
    else {
        return usize::MAX;
    };
    let mut files = Files::default();
    files.add("Lib.antt", prelude, 0);
    let mut generated = Module::default();
    generated.open(path("Prelude"));
    generated.define(
        "value",
        Term::snippet("Option (List ℕ)", 0, 1, ""),
        Term::snippet(expression, 0, 2, ""),
        false,
        3,
    );
    let mut project = Project::default();
    project.add_files(&path("Prelude"), files);
    project.add_module(&path("Generated"), generated);
    project.compute(&path("Generated"), "value");
    let report = antt_facade::check(project, cache, 1);
    if !report.is_accepted() || report.computed_count() != 1 {
        for index in 0..report.error_count() {
            eprintln!("{}", report.error(index).message());
        }
        return usize::MAX;
    }
    let bytes = report.computed(0);
    if bytes.len() <= capacity {
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), output, bytes.len()) };
    }
    bytes.len()
}
