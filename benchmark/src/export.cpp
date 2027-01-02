#define main original
#include "bench_base.cpp"
#undef main
int main(int argc, char** argv) {
    // usage: export tag m K city seed out_path
    assert(argc == 7);
    auto path = std::string(argv[6]);
    assert(!std::ifstream(path));
    char* args[] = {argv[0], argv[1], argv[2], argv[3], argv[4], argv[5], (char*)"1", (char*)"unused", (char*)"dense"};
    train_path = path;
    return original(9, args);
}
