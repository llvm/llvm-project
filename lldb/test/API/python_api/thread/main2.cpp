#include <stdio.h>
#include <stdlib.h>
#include <stdio.h>

int a(int);
int b(int);
int c(int);

int a(int val)
{
    if (val <= 1)
        return b(val);
    else if (val >= 3)
        return c(val);

    return val;
}

int b(int val)
{
    int rc = c(val);
    int puts_val = puts("I am a string\n"); // thread step-out of puts into function b.
    if (!puts_val)
        return -1;
    else
        printf("ptr=%d\n", puts_val);
    return rc;                // we should reach here after 3 step-over's.
}

int c(int val)
{
    return val + 3;
}

int main (int argc, char const *argv[])
{
    int A1 = a(1);
    printf("a(1) returns %d\n", A1);
    
    int B2 = b(2);
    printf("b(2) returns %d\n", B2);
    
    int A3 = a(3);
    printf("a(3) returns %d\n", A3);
    
    return 0;
}
