#include <stdio.h>

int main(int argc, char** argv) {
  constexpr int q = 2;
   _BitInt(q) ok = 1;
  puts("ok");
	return 0;
}
