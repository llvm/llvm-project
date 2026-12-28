extern int chosen(void);
extern int split_chosen(void);

int main(void) { return chosen() != 42 || split_chosen() != 7; }
