#pragma once

#include <cstdio>

int osmium_build_number(void);

const char * osmium_commit(void);
const char * osmium_compiler(void);

const char * osmium_build_target(void);
const char * osmium_build_info(void);

void osmium_print_build_info(const char *, FILE * = stderr);
