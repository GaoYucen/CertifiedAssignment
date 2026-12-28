#define main run_snapshot
#include "bench_r08.cpp"
#undef main
int main() {
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream fields(line);
        std::vector<std::string> cmd{"bench"};
        for (std::string value; fields >> value;) cmd.push_back(value);
        if (cmd.size() < 2) continue;
        std::vector<char*> argv;
        for (auto& t : cmd) argv.push_back(t.data());
        if (run_snapshot(int(argv.size()), argv.data()) != 0) return 1;
        std::cout << "OK " << cmd.at(7) << std::endl;
    }
    return 0;
}
