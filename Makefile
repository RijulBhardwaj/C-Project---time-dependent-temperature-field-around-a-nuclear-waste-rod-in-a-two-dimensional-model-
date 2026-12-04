CC     ?= gcc
CFLAGS ?= -O2 -Wall -Wextra -std=c99 -pedantic

all: rod_c

rod_c: PSPPROJECT-1.c
	$(CC) $(CFLAGS) -o $@ $< -lm

run: rod_c
	./rod_c

test: rod_c
	python3 -m pytest -q

clean:
	rm -f rod_c

.PHONY: all run test clean
