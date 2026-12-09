# Resume build.sh bit from impl_1's post-place checkpoint: route, reports, bitstream and the overlay files as build.tcl writes them.
# vivado -mode batch -source route_resume.tcl -tclargs <OUT> [JOBS]
set out [lindex $argv 0]
set jobs [expr {[llength $argv] > 1 ? [lindex $argv 1] : 2}]
set impl $out/prj/sienna.runs/impl_1
set_param general.maxThreads $jobs
open_checkpoint $impl/sienna_bd_wrapper_physopt.dcp
route_design
write_checkpoint -force $impl/sienna_bd_wrapper_routed_resumed.dcp
file mkdir $out/rpt
report_utilization -file $out/rpt/util.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $out/rpt/util_hier.rpt
report_timing_summary -max_paths 20 -file $out/rpt/timing.rpt
report_power -file $out/rpt/power.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
write_bitstream -force $impl/sienna_bd_wrapper.bit
file mkdir $out/overlay
file copy -force $impl/sienna_bd_wrapper.bit $out/overlay/sienna.bit
file copy -force [lindex [glob $out/prj/sienna.gen/sources_1/bd/sienna_bd/hw_handoff/sienna_bd.hwh] 0] $out/overlay/sienna.hwh
puts "== bit done: WNS $wns ns; $out/overlay/sienna.bit + sienna.hwh"
if {$wns < 0} { puts "== WARNING: timing not met (WNS $wns ns)" }
