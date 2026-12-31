extern int chosen(void);
extern int split_chosen(void);

int external_implementation(void) { return 7; }

int main(void) { return chosen() != 42 || split_chosen() != 7; }
