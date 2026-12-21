static const int64_t __constant_xi64 = 1;
class Model {
public:
  int64_t fieldName0[1];
  int64_t fieldName1[1];
  int64_t fieldName2[1];
  int64_t fieldName3[1];
  int64_t fieldName4[1];
  int64_t fieldName5[1];
  int64_t fieldName6[1];
  int64_t fieldName7[1];
  int64_t fieldName8[1];
  int64_t fieldName9[1];
  int64_t fieldName10[1];
  int64_t fieldName11[1];
  int64_t fieldName12[1];
  int64_t fieldName13[1];
  int64_t fieldName14[1];
  int64_t fieldName15[1];
  int64_t fieldName16[1];
  int64_t fieldName17[1];
  int64_t fieldName18[1];
  int64_t fieldName19[1];
  int64_t fieldName20[1];
  int64_t fieldName21[1];
  int64_t fieldName22[1];
  int64_t fieldName23[1];
  int64_t fieldName24[1];
  int64_t fieldName25[1];
  int64_t fieldName26[1];
  int32_t fieldName27[1];
  int64_t fieldName28[1];
  int64_t fieldName29[1];
  int64_t fieldName30[1];
  int64_t fieldName31[1];
  int64_t fieldName32[1];
  int64_t fieldName33[1];
  int64_t fieldName34[1];
  int64_t fieldName35[1];
  int64_t fieldName36[1];
  float fieldName37[1];
  int64_t fieldName38[1];
  float fieldName39[1];
  const std::map<std::string, std::pair<char *, size_t>> reflectionMap = {
      {"callsite_cost",
       {reinterpret_cast<char *>(&fieldName0), sizeof(fieldName0)}},
      {"is_multiple_blocks",
       {reinterpret_cast<char *>(&fieldName1), sizeof(fieldName1)}},
      {"caller_conditionally_executed_blocks",
       {reinterpret_cast<char *>(&fieldName2), sizeof(fieldName2)}},
      {"cold_cc_penalty",
       {reinterpret_cast<char *>(&fieldName3), sizeof(fieldName3)}},
      {"callee_conditionally_executed_blocks",
       {reinterpret_cast<char *>(&fieldName4), sizeof(fieldName4)}},
      {"callee_users",
       {reinterpret_cast<char *>(&fieldName5), sizeof(fieldName5)}},
      {"callee_basic_block_count",
       {reinterpret_cast<char *>(&fieldName6), sizeof(fieldName6)}},
      {"nr_ctant_params",
       {reinterpret_cast<char *>(&fieldName7), sizeof(fieldName7)}},
      {"load_relative_intrinsic",
       {reinterpret_cast<char *>(&fieldName8), sizeof(fieldName8)}},
      {"jump_table_penalty",
       {reinterpret_cast<char *>(&fieldName9), sizeof(fieldName9)}},
      {"unsimplified_common_instructions",
       {reinterpret_cast<char *>(&fieldName10), sizeof(fieldName10)}},
      {"indirect_call_penalty",
       {reinterpret_cast<char *>(&fieldName11), sizeof(fieldName11)}},
      {"load_elimination",
       {reinterpret_cast<char *>(&fieldName12), sizeof(fieldName12)}},
      {"is_caller_avail_external",
       {reinterpret_cast<char *>(&fieldName13), sizeof(fieldName13)}},
      {"call_penalty",
       {reinterpret_cast<char *>(&fieldName14), sizeof(fieldName14)}},
      {"cost_estimate",
       {reinterpret_cast<char *>(&fieldName15), sizeof(fieldName15)}},
      {"case_cluster_penalty",
       {reinterpret_cast<char *>(&fieldName16), sizeof(fieldName16)}},
      {"node_count",
       {reinterpret_cast<char *>(&fieldName17), sizeof(fieldName17)}},
      {"call_argument_setup",
       {reinterpret_cast<char *>(&fieldName18), sizeof(fieldName18)}},
      {"sroa_savings",
       {reinterpret_cast<char *>(&fieldName19), sizeof(fieldName19)}},
      {"lowered_call_arg_setup",
       {reinterpret_cast<char *>(&fieldName20), sizeof(fieldName20)}},
      {"threshold",
       {reinterpret_cast<char *>(&fieldName21), sizeof(fieldName21)}},
      {"dead_blocks",
       {reinterpret_cast<char *>(&fieldName22), sizeof(fieldName22)}},
      {"constant_args",
       {reinterpret_cast<char *>(&fieldName23), sizeof(fieldName23)}},
      {"sroa_losses",
       {reinterpret_cast<char *>(&fieldName24), sizeof(fieldName24)}},
      {"simplified_instructions",
       {reinterpret_cast<char *>(&fieldName25), sizeof(fieldName25)}},
      {"num_loops",
       {reinterpret_cast<char *>(&fieldName26), sizeof(fieldName26)}},
      {"step_type",
       {reinterpret_cast<char *>(&fieldName27), sizeof(fieldName27)}},
      {"edge_count",
       {reinterpret_cast<char *>(&fieldName28), sizeof(fieldName28)}},
      {"is_callee_avail_external",
       {reinterpret_cast<char *>(&fieldName29), sizeof(fieldName29)}},
      {"nested_inlines",
       {reinterpret_cast<char *>(&fieldName30), sizeof(fieldName30)}},
      {"caller_basic_block_count",
       {reinterpret_cast<char *>(&fieldName31), sizeof(fieldName31)}},
      {"last_call_to_static_bonus",
       {reinterpret_cast<char *>(&fieldName32), sizeof(fieldName32)}},
      {"nested_inline_cost_estimate",
       {reinterpret_cast<char *>(&fieldName33), sizeof(fieldName33)}},
      {"callsite_height",
       {reinterpret_cast<char *>(&fieldName34), sizeof(fieldName34)}},
      {"constant_offset_ptr_args",
       {reinterpret_cast<char *>(&fieldName35), sizeof(fieldName35)}},
      {"switch_penalty",
       {reinterpret_cast<char *>(&fieldName36), sizeof(fieldName36)}},
      {"discount",
       {reinterpret_cast<char *>(&fieldName37), sizeof(fieldName37)}},
      {"caller_users",
       {reinterpret_cast<char *>(&fieldName38), sizeof(fieldName38)}},
      {"reward",
       {reinterpret_cast<char *>(&fieldName39), sizeof(fieldName39)}}};
  char *getBufferForName(std::string v1) {
    std::pair<char *, size_t> v2 = reflectionMap.at(v1);
    char *v3 = v2.first;
    return v3;
  }
  int64_t operator()() {
    int64_t v1 = 1;
    return v1;
  }
};
