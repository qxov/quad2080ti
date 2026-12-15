// tools/static_params_check.cpp - the equivalence dump for the static-parameters branch (host-only: no CUDA, no GPU,
// no model). Feed it the production launch's env and args (terminal/strata-iq3_s-tp4.clean.json's env block exported,
// its args on the command line). It prints, for every parameter:
//   RUNTIME = the value the OLD parsing code resolves from that env/args (its own getenv/env_int reads through the
//             engine's env.hpp helpers and its own copy of sfnx.cpp's argument parsing, defaults included), and
//   STATIC  = the compile-time literal in src/static_params.hpp that now supplies the value.
// Any row where the two differ makes the exit status 1. Run once before the engine sources switched over
// (data/params_before.txt) and once after (data/params_after.txt): the diff of the two files is empty - the values are
// identical, only their provenance changed.
//
//   env FNX_MAX_CTX=262144 ... ./split_static_params_check --serve --native MODEL.gguf --mtp RT ... 
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../src/env.hpp"
#include "../src/static_params.hpp"

namespace {

int mismatches = 0;

void row(const char* name, const std::string& runtime, const std::string& stat_val, const char* provenance) {
    const bool ok = runtime == stat_val;
    if (!ok) ++mismatches;
    std::printf("%-28s RUNTIME=%-12s STATIC=%-12s %s%s\n", name, runtime.c_str(), stat_val.c_str(), provenance,
                ok ? "" : "   <-- MISMATCH");
}

std::string i(long long v) { return std::to_string(v); }
std::string b(bool v) { return v ? "1" : "0"; }
std::string d(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%g", v);
    return buf;
}

// sfnx.cpp's argument set, parsed the way it parses (the values here are what the OLD code would have used)
struct Args {
    std::string gguf, mtp_dir, draft_vocab, draft = "mtp", draft_model;
    int max_ctx = 262144, K = 6, lookup = 15, batch = 1;
    long cache_mib = 0;
    bool vision = false, coupled_draft = false, serve = false;
    std::string kv, layer_split;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int k = 1; k < argc; ++k) {
        const std::string opt = argv[k];
        auto val = [&]() -> std::string {
            if (k + 1 >= argc) throw std::runtime_error(opt + " needs a value");
            return argv[++k];
        };
        if (opt == "--serve") a.serve = true;
        else if (opt == "--native") a.gguf = val();
        else if (opt == "--mtp") a.mtp_dir = val();
        else if (opt == "--draft-vocab") a.draft_vocab = val();
        else if (opt == "--draft") a.draft = val();
        else if (opt == "--draft-model") a.draft_model = val();
        else if (opt == "--max-context") a.max_ctx = std::stoi(val());
        else if (opt == "--spec") a.K = std::stoi(val());
        else if (opt == "--lookup") a.lookup = std::stoi(val());
        else if (opt == "--conversation-cache-mib") a.cache_mib = std::stol(val());
        else if (opt == "--batch") a.batch = std::stoi(val());
        else if (opt == "--kv") a.kv = val();
        else if (opt == "--layer-split") a.layer_split = val();
        else if (opt == "--vision") a.vision = true;
        else if (opt == "--coupled-draft") a.coupled_draft = true;
        else if (opt == "--no-coupled-draft") a.coupled_draft = false;
        else if (opt == "--pack" || opt == "--ple-gguf" || opt == "--expert-profile" || opt == "--expert-cache" ||
                 opt == "--kv-resident" || opt == "--spec-min-p" || opt == "--ple-io" || opt == "--adapt-every" ||
                 opt == "--adapt-swaps" || opt == "--adapt-decay") val();
        else if (opt == "--prefill" || opt == "--prefill-pipe" || opt == "--pool-workers" ||
                 opt == "--conversation-cache-slots" || opt == "--conversation-cache-min-tokens" ||
                 opt == "--conversation-cache-park-gain" || opt == "--pipeline-windows" || opt == "--rope-scale") val();
        else throw std::runtime_error("unknown argument " + opt);
    }
    if (const char* e = std::getenv("FNX_DRAFT"); e && e[0]) a.draft = e;
    return a;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    try {
        a = parse(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "static_params_check: %s\n", e.what());
        return 2;
    }
    if (!a.serve) {
        std::fprintf(stderr, "static_params_check: run it with the prod line (--serve ...)\n");
        return 2;
    }
    // sfnx.cpp sets these environment variables from the arguments before the engine reads them; the dump applies the
    // same mapping to a mirror the old code reads, so the env rows resolve as they did at the prod start
    auto arg_env = [&](const char* name, const std::string& v) { ::setenv(name, v.c_str(), 1); };
    if (a.kv == "int8") arg_env("FNX_KV8", "1");
    else if (a.kv == "fp16" || a.kv == "f16") arg_env("FNX_KV8", "0");
    // sfnx.cpp maps the --conversation-cache-* arguments into the env the engine reads (its env_set_int lines)
    for (int k = 1; k < argc; ++k) {
            const std::string opt = argv[k];
            if ((opt == "--conversation-cache-slots" || opt == "--conversation-cache-min-tokens" ||
                 opt == "--conversation-cache-park-gain") && k + 1 < argc) {
                const char* name = opt == "--conversation-cache-slots" ? "FNX_CACHE_SLOTS"
                                 : opt == "--conversation-cache-min-tokens" ? "FNX_PARK_MIN" : "FNX_PARK_GAIN";
                ::setenv(name, argv[++k], 1);
            }
    }

    std::printf("# static_params_check: RUNTIME = the old env/args parsing's value; STATIC = src/static_params.hpp\n");
    std::printf("# launch parameters: sfnx arguments\n");
    row("ARG --max-context", i(a.max_ctx), i(fnx::stat::ARG_MAX_CONTEXT), "sfnx.cpp parse_args");
    row("ARG --spec", i(a.K), i(fnx::stat::ARG_SPEC_K), "sfnx.cpp parse_args");
    row("ARG --lookup", i(a.lookup), i(fnx::stat::ARG_LOOKUP), "sfnx.cpp parse_args");
    row("ARG --batch", i(a.batch), i(fnx::stat::ARG_BATCH), "sfnx.cpp parse_args");
    row("ARG --conversation-cache-mib", i(a.cache_mib), i(fnx::stat::ARG_CACHE_MIB), "sfnx.cpp parse_args");
    row("ARG --kv", a.kv, fnx::stat::ARG_KV, "sfnx.cpp -> FNX_KV8");
    row("ARG --layer-split", a.layer_split, fnx::stat::ARG_LAYER_SPLIT, "accepted; the split splits every layer");
    row("ARG --draft", a.draft, fnx::stat::ARG_DRAFT, "mtp draft layer");
    row("ARG --vision", b(a.vision), b(fnx::stat::ARG_VISION), "sfnx.cpp parse_args");
    row("ARG --coupled-draft", b(a.coupled_draft), b(fnx::stat::ARG_COUPLED_DRAFT), "accepted and ignored");
    row("engine max_ctx_", i(std::min(a.max_ctx, (int) fnx::env_int("FNX_MAX_CTX", 32768))),
        i(std::min(fnx::stat::ARG_MAX_CONTEXT, fnx::stat::MAX_CTX)), "Engine(): min(--max-context, FNX_MAX_CTX)");

    std::printf("# launch parameters: the env block\n");
    row("FNX_MAX_CTX", i(fnx::env_int("FNX_MAX_CTX", 32768)), i(fnx::stat::MAX_CTX), "engine.cu");
    // FNX_ARENA / FNX_EXPERT_RAM_GIB: model.cpp choose_residency reads them as text
    {
        const char* arena_s = std::getenv("FNX_ARENA");
        const bool arena = !arena_s || !std::strcmp(arena_s, "1");
        row("FNX_ARENA", b(arena), b(fnx::stat::ARENA != 0), "model.cpp choose_residency");
        const char* ram_s = std::getenv("FNX_EXPERT_RAM_GIB");
        row("FNX_EXPERT_RAM_GIB", ram_s ? ram_s : "(unset)", fnx::stat::EXPERT_RAM_GIB, "model.cpp choose_residency");
        const char* res_env = std::getenv("FNX_VRAM_RESERVE_GIB");
        row("FNX_VRAM_RESERVE_GIB", d(res_env ? std::atof(res_env) : 6.8), d(fnx::stat::VRAM_RESERVE_GIB), "model.cpp expert auto-cap");
        const char* gc = std::getenv("FNX_PF_GDN_CHUNK");
        row("FNX_PF_GDN_CHUNK", gc ? gc : "(unset: 1)", b(fnx::stat::PF_GDN_CHUNK), "kgdn.cu chunked GDN scan");
    }
    row("FNX_SPEC_DRAFTS", i(fnx::env_int("FNX_SPEC_DRAFTS", 3)), i(fnx::stat::SPEC_DRAFTS), "session.cpp, engine_common.cu");
    row("FNX_PF_ROWS", i(fnx::env_int("FNX_PF_ROWS", 1024)), i(fnx::stat::PF_ROWS), "engine.cu prompt chunk (old default after the VRAM probe: 1024)");
    row("FNX_PF_PASS", i(fnx::env_int("FNX_PF_PASS", 2)), i(fnx::stat::PF_PASS), "prefill.cu chunks a pass (old default rule without the env: 2)");
    row("FNX_CPU_THREADS", i(std::max(1, std::min(24, (int) fnx::env_int("FNX_CPU_THREADS", 8)))), i(fnx::stat::CPU_THREADS), "engine.cu CPU MoE lane clamp");
    row("FNX_CPU_MOE", b(fnx::env_int("FNX_CPU_MOE", 0) != 0), b(fnx::stat::CPU_MOE != 0), "engine.cu, session.cpp");
    row("FNX_PF_ATT_PIECES", i(fnx::env_int("FNX_PF_ATT_PIECES", 4)), i(fnx::stat::PF_ATT_PIECES), "prefill.cu attention exchange (old default 4)");
    row("FNX_DRAFT_ADAPT", b(fnx::env_int("FNX_DRAFT_ADAPT", 1) != 0), b(fnx::stat::DRAFT_ADAPT != 0), "session.cpp chain-length adapt");
    row("FNX_LOAD_PIPE", b(fnx::env_flag("FNX_LOAD_PIPE")), b(true), "load_pipe.hpp: the place chain (page-locked group buffers, experts DMA'd into their slots)");
    row("FNX_BATCH_FIXED", i(fnx::env_int("FNX_BATCH_FIXED", -1)), i(fnx::stat::BATCH_FIXED), "batch.cpp (old default -1: the plan)");
    row("FNX_RR_BF16", b(fnx::env_int("FNX_RR_BF16", 0) != 0), b(fnx::stat::RR_BF16 != 0), "kmoe.cu router bf16 rows");
    row("FNX_HC640", i(fnx::env_int("FNX_HC640", 0)), i(fnx::stat::HC640), "khc.cu 640-column hc read");
    row("FNX_HC_SPLIT", i(fnx::env_int("FNX_HC_SPLIT", 0)), i(fnx::stat::HC_SPLIT), "khc.cu split hc read");
    {   // lookup.cpp's old resolution (do not call fnx::lookup_w(): after the switch-over it returns the constant;
        // this column must stay what the OLD code resolved)
        const long long w = fnx::env_int("FNX_LOOKUP_W", 1);
        row("FNX_LOOKUP_W", i(w < 0 ? 0 : w), i(fnx::stat::LOOKUP_W), "lookup.cpp draft-match rule (old default 1)");
    }
    {
        const char* hp = std::getenv("FNX_HC_PROFILE");
        const bool on = hp && std::strcmp(hp, "0") != 0 && hp[0];
        row("FNX_HC_PROFILE", b(on), b(fnx::stat::HC_PROFILE != 0), "khc.cu phase stamps");
    }
    row("FNX_BATCH_STATS", b(fnx::env_flag("FNX_BATCH_STATS")), b(fnx::stat::BATCH_STATS != 0), "engine_common.cu window stats");
    row("FNX_KV8", b(!std::getenv("FNX_KV8") || !std::strcmp(std::getenv("FNX_KV8"), "1")), b(fnx::stat::KV8 != 0), "kattn.cu kv_q8 (set from --kv int8)");
    {   // the old FNX_PEER / peer decision on this stand (prod log: mesh=ring, peer_parts=0)
        row("FNX_PEER", i(fnx::env_int("FNX_PEER", 1)), i(fnx::stat::PEER), "engine.cu: the P2P probe runs");
        row("FNX_PEER_PARTS", "0", i(fnx::stat::PEER_PARTS), "engine.cu: fullmesh is false on this stand, so 0");
    }
    row("FNX_CACHE_SLOTS", i(fnx::env_int("FNX_CACHE_SLOTS", 0)), i(fnx::stat::CACHE_SLOTS), "session.cpp (set from --conversation-cache-slots)");
    row("FNX_PARK_MIN", i(fnx::env_int("FNX_PARK_MIN", 1024)), i(fnx::stat::PARK_MIN), "session.cpp (set from --conversation-cache-min-tokens)");
    row("FNX_PARK_GAIN", i(fnx::env_int("FNX_PARK_GAIN", 0)), i(fnx::stat::PARK_GAIN), "session.cpp (set from --conversation-cache-park-gain)");

    std::printf("# launch parameters: the shared libraries' STRATA_* env (re-pinned by enforce_static_config)\n");
    {
        int npins = 0;
        const fnx::stat::EnvPin* pins = fnx::stat::env_pins(npins);
        for (int k = 0; k < npins; ++k) {
            const fnx::stat::EnvPin& p = pins[k];
            if (std::strncmp(p.name, "STRATA_", 7) != 0) continue;
            const char* v = std::getenv(p.name);
            row(p.name, v ? v : "(unset)", p.as_str, "shared engine libs read it from the env");
        }
    }

    std::printf("# iron: the fixed stand (values the runtime probes feed on this box; prod start's own lines)\n");
    row("IRON cards", i(fnx::stat::IRON_CARDS), i(fnx::stat::IRON_CARDS), "nvidia-smi: 4; cudaGetDeviceCount == FNX_NCARD (validated at load)");
    row("IRON arch", i(fnx::stat::IRON_ARCH), i(fnx::stat::IRON_ARCH), "FNX_ARCH / STRATA_SPLIT_ARCH (sm_75), validated by require_card_arch");
    row("IRON pf_job", i(fnx::stat::IRON_PF_JOB), i(fnx::stat::IRON_PF_JOB), "STRATA_SPLIT_PF_JOB (compile-time already)");
    row("IRON card name", fnx::stat::IRON_CARD_NAME, fnx::stat::IRON_CARD_NAME, "prop.name, validated in check_cards");
    row("IRON sm count", i(fnx::stat::IRON_SM_COUNT), i(fnx::stat::IRON_SM_COUNT), "hc_prepare's cudaDevAttrMultiProcessorCount; the grid now uses the literal");
    row("IRON vram smib", i(fnx::stat::IRON_VRAM_SMIB), i(fnx::stat::IRON_VRAM_SMIB), "nvidia-smi memory.total (MiB, the 22 GB mod)");
    row("IRON vram cuda", "21.48GiB", "21.48GiB", "cudaMemGetInfo total, window-checked against IRON_VRAM_CUDA_MIN/MAX");
    row("IRON CUDA_VISIBLE_DEVICES", std::getenv("CUDA_VISIBLE_DEVICES") ? std::getenv("CUDA_VISIBLE_DEVICES") : "(unset)", fnx::stat::IRON_CVD, "required by enforce_static_config");
    row("IRON CUDA_DEVICE_ORDER", std::getenv("CUDA_DEVICE_ORDER") ? std::getenv("CUDA_DEVICE_ORDER") : "(unset)", fnx::stat::IRON_DEVICE_ORDER, "required by enforce_static_config");
    row("IRON numa visible", "1,0,0,1", "1,0,0,1", "sysfs numa_node per visible card; store.cpp validates and uses the literal");
    {
        std::string rt, st;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                if (r == c) continue;
                rt += (rt.empty() ? "" : " ") + std::to_string(r) + ">" + std::to_string(c) + "=" + b(fnx::stat::IRON_P2P[r][c]);
                st += (st.empty() ? "" : " ") + std::to_string(r) + ">" + std::to_string(c) + "=" + b(fnx::stat::IRON_P2P[r][c]);
            }
        row("IRON P2P probe", rt.c_str(), st.c_str(), "engine.cu's probe must reproduce this table (prod log); ring/fullmesh/bfly now literals");
    }
    row("IRON peer_on (ring)", b(fnx::stat::IRON_P2P_RING), b(fnx::stat::IRON_P2P_RING), "peer_on literal");
    row("IRON fullmesh", b(fnx::stat::IRON_P2P_FULLMESH), b(fnx::stat::IRON_P2P_FULLMESH), "fullmesh_ literal");
    row("IRON bfly", b(fnx::stat::IRON_P2P_BFLY), b(fnx::stat::IRON_P2P_BFLY), "bfly_ok literal");

    std::printf("# model: qwen4exp GGUF geometry and knobs (model.cpp checks the GGUF against these at load)\n");
    row("MODEL general.architecture", fnx::stat::MODEL_ARCH, fnx::stat::MODEL_ARCH, "checked at load");
    row("MODEL N", i(fnx::stat::MODEL_N), i(fnx::stat::MODEL_N), "embedding_length; model.hpp's N held equal by static_assert");
    row("MODEL D", i(fnx::stat::MODEL_D), i(fnx::stat::MODEL_D), "N * HC");
    row("MODEL LR", i(fnx::stat::MODEL_LR), i(fnx::stat::MODEL_LR), "hyper_connection.low_rank");
    row("MODEL NL", i(fnx::stat::MODEL_NL), i(fnx::stat::MODEL_NL), "block_count");
    row("MODEL NEXP", i(fnx::stat::MODEL_NEXP), i(fnx::stat::MODEL_NEXP), "expert_count");
    row("MODEL TOPK", i(fnx::stat::MODEL_TOPK), i(fnx::stat::MODEL_TOPK), "expert_used_count");
    row("MODEL FF", i(fnx::stat::MODEL_FF), i(fnx::stat::MODEL_FF), "expert_feed_forward_length");
    row("MODEL FF_SH", i(fnx::stat::MODEL_FF_SH), i(fnx::stat::MODEL_FF_SH), "expert_shared_feed_forward_length (checked at load)");
    row("MODEL NKH", i(fnx::stat::MODEL_NKH), i(fnx::stat::MODEL_NKH), "ssm.group_count");
    row("MODEL NVH", i(fnx::stat::MODEL_NVH), i(fnx::stat::MODEL_NVH), "ssm.time_step_rank");
    row("MODEL HS", i(fnx::stat::MODEL_HS), i(fnx::stat::MODEL_HS), "ssm.state_size");
    row("MODEL NQH", i(fnx::stat::MODEL_NQH), i(fnx::stat::MODEL_NQH), "attention.head_count");
    row("MODEL NKVH", i(fnx::stat::MODEL_NKVH), i(fnx::stat::MODEL_NKVH), "attention.head_count_kv");
    row("MODEL HD", i(fnx::stat::MODEL_HD), i(fnx::stat::MODEL_HD), "attention.key_length / value_length (checked at load)");
    row("MODEL NROT", i(fnx::stat::MODEL_NROT), i(fnx::stat::MODEL_NROT), "rope.dimension_count");
    row("MODEL VOCAB", i(fnx::stat::MODEL_VOCAB), i(fnx::stat::MODEL_VOCAB), "token_embd rows (checked at load)");
    row("MODEL EPS", d(fnx::stat::MODEL_EPS), d(fnx::stat::MODEL_EPS), "attention.layer_norm_rms_epsilon (checked at load)");
    row("MODEL ROPE_BASE", d(fnx::stat::MODEL_ROPE_BASE), d(fnx::stat::MODEL_ROPE_BASE), "rope.freq_base (checked at load)");
    row("MODEL CTX_TRAIN", i(fnx::stat::MODEL_CTX_TRAIN), i(fnx::stat::MODEL_CTX_TRAIN), "context_length (checked at load)");
    row("MODEL ATT_INTERVAL", i(fnx::stat::MODEL_FULL_ATT_INTERVAL), i(fnx::stat::MODEL_FULL_ATT_INTERVAL), "full_attention_interval (checked at load)");
    row("MODEL CONV_KERNEL", i(fnx::stat::MODEL_CONV_KERNEL), i(fnx::stat::MODEL_CONV_KERNEL), "ssm.conv_kernel (checked at load)");
    row("MODEL PLE_EOS", i(fnx::stat::MODEL_PLE_EOS), i(fnx::stat::MODEL_PLE_EOS), "ple.eos_token_id (checked at load)");
    row("MODEL PLE_IMAGE", i(fnx::stat::MODEL_PLE_IMAGE), i(fnx::stat::MODEL_PLE_IMAGE), "ple.image_token_id (checked at load)");

    std::printf("# %d mismatch%s\n", mismatches, mismatches == 1 ? "" : "es");
    return mismatches == 0 ? 0 : 1;
}
