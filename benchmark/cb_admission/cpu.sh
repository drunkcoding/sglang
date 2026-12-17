#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m pytest -q -rs test/registered/unit/managers/{test_cb_compute_bound_admission,test_prefill_adder,test_bounded_lpm,test_bounded_lpm_v2,test_scheduler_held_row_admission,test_prefill_demand_agreement,test_scheduler_running_reqs,test_schedule_policy,test_scheduler_prefill_decode_interval}.py test/registered/unit/{test_server_args_cli_metadata,test_server_args_namespaces,server_args/test_resolution_hook_registry,server_args/test_server_args_docs_coverage}.py
