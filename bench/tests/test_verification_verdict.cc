// A run whose verification fails ends through FailBenchmarkVerification
// with status 3. It prints its structured verdict first, so a caller that
// reads BLOX_VERIFICATION_JSON records a failed verdict, not a missing one;
// a run prints exactly one verdict, even when an earlier trial passed.
#include <sys/wait.h>

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmark.h"
#include "builder.h"
#include "command_line.h"

namespace
{

const char kFailingRun[] = "--failing-run";
const char kFailingNamedRun[] = "--failing-named-run";
const char kSecondTrialFails[] = "--second-trial-fails";
const char kSecondTrialFailsNamed[] = "--second-trial-fails-named";
const std::string kFailedVerdict =
    "BLOX_VERIFICATION_JSON={\"schema\":\"blox.verification.v1\","
    "\"passed\":false}";

void Require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

// Verified trials on a small generated graph, through either
// BenchmarkKernel, whose verifier rejects every result, or every result
// after the first; neither run returns.
int FailingRun(const std::string &mode)
{
    const bool second_fails =
        mode == kSecondTrialFails || mode == kSecondTrialFailsNamed;
    std::vector<std::string> words = {
        "test_verification_verdict", "-g", "4", "-n",
        second_fails ? "2" : "1", "-v"};
    std::vector<char *> argv;
    for (auto &word : words)
        argv.push_back(&word[0]);
    argv.push_back(nullptr);
    CLApp cli(static_cast<int>(words.size()), argv.data(), "verdict");
    Require(cli.ParseArgs(), "no graph input");
    Builder builder(cli);
    Graph graph = builder.MakeGraph();
    int calls = 0;
    const auto kernel = [](const Graph &) { return 0; };
    const auto stats = [](const Graph &, int) {};
    const auto verify = [&calls, second_fails](const Graph &, int) {
        return second_fails && calls++ == 0;
    };
    if (mode == kFailingNamedRun || mode == kSecondTrialFailsNamed)
        BenchmarkKernel(
            cli, graph, kernel, stats, verify, "verdict",
            [](const Graph &, int) { return nlohmann::json(); });
    else
        BenchmarkKernel(cli, graph, kernel, stats, verify);
    return 0;
}

void TestFailedRunPrintsVerdictBeforeExit(
    const std::string &binary, const char *mode)
{
    const std::string command = binary + " " + mode + " 2>&1";
    FILE *pipe = popen(command.c_str(), "r");
    Require(pipe != nullptr, "cannot start the failing run");
    std::string output;
    char buffer[4096];
    for (size_t read; (read = fread(buffer, 1, sizeof(buffer), pipe)) > 0;)
        output.append(buffer, read);
    const int status = pclose(pipe);
    const std::string run = std::string(mode) + ": ";
    Require(
        WIFEXITED(status) && WEXITSTATUS(status) == 3,
        run + "a failed verification did not exit with status 3");
    const auto verdict = output.find(kFailedVerdict);
    Require(
        verdict != std::string::npos,
        run + "a failed run printed no failed verdict");
    Require(
        output.find("BLOX_VERIFICATION_JSON=") == verdict &&
            output.find("BLOX_VERIFICATION_JSON=", verdict + 1) ==
                std::string::npos,
        run + "a failed run did not print exactly one verdict");
    const auto failure = output.find("Verification Failure");
    Require(
        failure != std::string::npos && verdict < failure,
        run + "the verdict did not precede the failure exit");
    if (
        std::string(mode) == kSecondTrialFails ||
        std::string(mode) == kSecondTrialFailsNamed)
    {
        const auto pass = output.find("Verification:           PASS");
        const auto fail = output.find("Verification:           FAIL");
        Require(
            pass != std::string::npos && fail != std::string::npos &&
                pass < fail && fail < verdict,
            run + "the passing trial did not precede the failing one");
    }
}

} // namespace

int main(int argc, char **argv)
{
    for (const char *mode : {kFailingRun, kFailingNamedRun, kSecondTrialFails,
          kSecondTrialFailsNamed})
    {
        if (argc > 1 && std::string(argv[1]) == mode)
            return FailingRun(mode);
    }
    try
    {
        for (const char *mode :
             {kFailingRun, kFailingNamedRun, kSecondTrialFails,
          kSecondTrialFailsNamed})
            TestFailedRunPrintsVerdictBeforeExit(argv[0], mode);
    }
    catch (const std::exception &error)
    {
        std::cerr << "verification verdict test failed: " << error.what()
                  << std::endl;
        return 1;
    }
    std::cout << "verification verdict tests passed" << std::endl;
    return 0;
}
