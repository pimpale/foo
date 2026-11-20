#include <stdio.h>
#include <stddefer.h>

int main()
{
	defer puts("deferred\n");
	puts("hello\n");
}
