# SIENNA on PYNQ: called by build.sh (vivado -mode batch -source build.tcl -tclargs <step> <out>), which writes files.f and incdirs.f.
#
# Block design (the MotorFatigueSoC layout):
#   zynq_ultra_ps_e  M_AXI_HPM0_FPD -> SmartConnect -> axi_dma_a, axi_dma_w and sienna's s_axi_ctrl (AXI-Lite registers)
#                    S_AXI_HP0_FPD  <- SmartConnect <- the DMAs' memory masters
#                    pl_clk0 at CLK_MHZ clocks everything; pl_ps_irq0 <- {dma_a mm2s, dma_a s2mm, dma_w mm2s, sienna irq}
#   axi_dma_a  MM2S -> sienna s_axis_a (input rows)     S2MM <- sienna m_axis_out (results, lanes merged in window order)
#   axi_dma_w  MM2S -> sienna s_axis_w (weight rows)
# Stream width = N words of the format (int8 N8: 64 bits), one matrix row per beat. Both DMAs run in simple (register) mode, which is
# what pynq's DMA driver drives.
#
# The wrapper's port names are the contract with rtl/sienna_axi.v: aclk, aresetn, s_axi_ctrl_*, s_axis_a_*, s_axis_w_*,
# m_axis_out_*, irq; parameters N, TILE_SIZE, NUM_LANES, WC_TILES, AXIS_W.

set step [lindex $argv 0]
set out  [lindex $argv 1]
foreach v {FMT N TILE LANES CLK_MHZ BOARD JOBS} { set $v $::env($v) }
set INSTANCES [expr {[info exists ::env(INSTANCES)] ? $::env(INSTANCES) : 1}]
if {$INSTANCES < 1 || $INSTANCES > 4} { error "INSTANCES $INSTANCES: 1 to 4 (one PS HP port each)" }
set WC_TILES [expr {[info exists ::env(WC_TILES)] ? $::env(WC_TILES) : 128}]
# EXTRA_GENERICS (environment, space-separated NAME=VALUE): more sienna_top parameters for ooc / syn, e.g. ACC_BANKS=2 RESULT_BANKS=2
set EXTRA_GENERICS [expr {[info exists ::env(EXTRA_GENERICS)] ? $::env(EXTRA_GENERICS) : ""}]

proc read_list {path} {
  set fh [open $path]; set l [split [string trim [read $fh]] "\n"]; close $fh; return $l
}
set files   [read_list $out/files.f]
set incdirs [read_list $out/incdirs.f]

switch -- $FMT {
  int8 { set defines {FMT_INT8}; set DW 8 }
  bf16 { set defines {FMT_BF16}; set DW 16 }
  fp32 { set defines {};         set DW 32 }
  default { error "FMT $FMT: int8, bf16 or fp32" }
}
# EXTRA_DEFINES (environment, space-separated): more defines for the whole design, e.g. FPGA_DSP (the multipliers in DSP slices)
if {[info exists ::env(EXTRA_DEFINES)] && $::env(EXTRA_DEFINES) ne ""} { lappend defines {*}$::env(EXTRA_DEFINES) }
# The RTL's output order: per-lane activation banks (sienna_pipe's G_ACT_LANES) put out each lane's own block, which the AXI core reports
# in VERSION (SIENNA_LANE_BLOCKS) so the driver reorders; older RTL keeps the round robin.
foreach f $files {
  if {[file tail $f] eq "sienna_pipe.sv"} {
    set fh [open $f]; set src [read $fh]; close $fh
    if {[string first "G_ACT_LANES" $src] >= 0} { lappend defines SIENNA_LANE_BLOCKS }
  }
}
puts "== defines: $defines"
set AXIS_W [expr {$N * $DW}]
if {[lsearch {32 64 128 256 512 1024} $AXIS_W] < 0} { error "a row is $AXIS_W bits: the DMA streams take 32 to 1024" }

set bp [lindex [get_board_parts -latest_file_version "*:${BOARD}:*"] 0]
if {$bp eq ""} {  # Vivado drops a board whose device isn't installed, so say which of the two is missing
  error [expr {[llength [glob -nocomplain $::env(XILINX_VIVADO)/../data/xhub/boards/XilinxBoardStore/boards/*/${BOARD}]]
    ? "the $BOARD board files are there but its device is not installed: add Zynq UltraScale+ MPSoC device support (Xilinx installer, Add Design Tools or Devices)"
    : "no board files for $BOARD: download them (Vivado: Tools > Vivado Store > Boards) or set BOARD"}]
}
set part [get_property PART_NAME [get_board_parts $bp]]
if {[llength [get_parts -quiet $part]] == 0} {
  error "device $part is not installed: add Zynq UltraScale+ MPSoC device support (Xilinx installer, Add Design Tools or Devices)"
}
set period [format %.3f [expr {1000.0 / $CLK_MHZ}]]
puts "== $step: $bp ($part), $INSTANCES x $FMT N=$N TILE=$TILE LANES=$LANES WC_TILES=$WC_TILES, rows $AXIS_W bits, $CLK_MHZ MHz ($period ns)"
file mkdir $out/rpt

# ---------------------------------------------------------------------------------------------------------------------------------
# ooc: sienna_top alone, out of context, then placed and routed: the real size and Fmax of the core before any wrapper exists.
# syn: the same synthesis only, its utilization (flat and by hierarchy, 9 levels): a quick size for an experiment.
if {$step eq "ooc" || $step eq "syn"} {
  foreach f $files { read_verilog -sv $f }
  synth_design -top sienna_top -part $part -mode out_of_context -include_dirs $incdirs -verilog_define $defines \
    -generic [concat [list SET_PORT=0 N=$N TILE_SIZE=$TILE NUM_LANES=$LANES WC_TILES=$WC_TILES] $EXTRA_GENERICS] -flatten_hierarchy rebuilt
  if {$step eq "syn"} {
    report_utilization -file $out/rpt/syn_util.rpt
    report_utilization -hierarchical -hierarchical_depth 9 -file $out/rpt/syn_util_hier.rpt
    puts "== syn done: [get_property STATS.LUTS [current_design]] LUTs; reports in $out/rpt"
    exit 0
  }
  create_clock -name clk -period $period [get_ports clk_i]
  report_utilization -file $out/rpt/ooc_synth_util.rpt
  report_utilization -hierarchical -hierarchical_depth 4 -file $out/rpt/ooc_synth_util_hier.rpt
  write_checkpoint -force $out/ooc_synth.dcp
  opt_design
  place_design
  route_design
  report_utilization -file $out/rpt/ooc_util.rpt
  report_utilization -hierarchical -hierarchical_depth 4 -file $out/rpt/ooc_util_hier.rpt
  report_timing_summary -max_paths 20 -file $out/rpt/ooc_timing.rpt
  report_ram_utilization -file $out/rpt/ooc_ram.rpt
  write_checkpoint -force $out/ooc_routed.dcp
  set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
  puts "== ooc done: WNS $wns ns at $CLK_MHZ MHz; reports in $out/rpt"
  exit 0
}

# ---------------------------------------------------------------------------------------------------------------------------------
# bd / bit: the project and its block design.
set prj $out/prj
create_project -force sienna $prj -part $part
set_property board_part $bp [current_project]
add_files -norecurse $files
foreach d $incdirs {  # the include files too, as headers: a module reference is parsed in the project, which wants them there
  foreach h [glob -nocomplain $d/*.svh] {
    add_files -norecurse $h
    set_property file_type {Verilog Header} [get_files $h]
  }
}
set_property include_dirs $incdirs [current_fileset]
set_property verilog_define $defines [current_fileset]
update_compile_order -fileset sources_1

create_bd_design sienna_bd
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
# HP ports for the DMAs: instance i's memory masters go to S_AXI_HP<i>_FPD (PSU__USE__S_AXI_GP<i+2>), so each has its own DDR path.
set hp_cfg {}
for {set i 0} {$i < $INSTANCES} {incr i} { lappend hp_cfg CONFIG.PSU__USE__S_AXI_GP[expr {$i + 2}] {1} }
set_property -dict [concat [list \
  CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
  CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $CLK_MHZ \
  CONFIG.PSU__USE__IRQ0 {1}] $hp_cfg] $ps

proc dma {name s2mm w} {
  set d [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma $name]
  set_property -dict [list CONFIG.c_include_sg {0} CONFIG.c_sg_length_width {26} CONFIG.c_addr_width {64} \
    CONFIG.c_include_mm2s {1} CONFIG.c_m_axi_mm2s_data_width $w CONFIG.c_m_axis_mm2s_tdata_width $w CONFIG.c_mm2s_burst_size {64} \
    CONFIG.c_include_s2mm $s2mm] $d
  if {$s2mm} {
    set_property -dict [list CONFIG.c_m_axi_s2mm_data_width $w CONFIG.c_s_axis_s2mm_tdata_width $w CONFIG.c_s2mm_burst_size {64}] $d
  }
  return $d
}

# Per instance i: sienna_<i> with axi_dma_a_<i> (input rows in, results back) and axi_dma_w_<i> (weight stream). With one instance the
# names keep the _0, so a notebook addresses every build the same way. Interrupts: each instance's S2MM (results landed) and its own
# irq (the layer done) on pl_ps_irq0, two bits per instance (8 at 4 instances); the MM2S channels are polled.
set irq [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat irq_concat]
set_property CONFIG.NUM_PORTS [expr {2 * $INSTANCES}] $irq
for {set i 0} {$i < $INSTANCES} {incr i} {
  dma axi_dma_a_$i 1 $AXIS_W
  dma axi_dma_w_$i 0 $AXIS_W
  set core [create_bd_cell -type module -reference sienna_axi sienna_$i]
  set_property -dict [list CONFIG.N $N CONFIG.TILE_SIZE $TILE CONFIG.NUM_LANES $LANES CONFIG.WC_TILES $WC_TILES CONFIG.AXIS_W $AXIS_W] $core
  # One clock: pl_clk0 to the core first, so the automation's "Auto" clocks pick it for the interconnects and the DMAs.
  connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins sienna_$i/aclk]
  foreach s [list axi_dma_a_$i/S_AXI_LITE axi_dma_w_$i/S_AXI_LITE sienna_$i/s_axi_ctrl] {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Master /zynq_ultra_ps_e_0/M_AXI_HPM0_FPD Slave /$s \
      intc_ip Auto Clk_xbar Auto Clk_master Auto Clk_slave Auto] [get_bd_intf_pins $s]
  }
  # The first master reaches the HP port through the slave pin (the rule refuses a master pin with no interconnect behind the slave
  # yet); the other two then join that interconnect from their own pins.
  set first 1
  foreach m [list axi_dma_a_$i/M_AXI_MM2S axi_dma_a_$i/M_AXI_S2MM axi_dma_w_$i/M_AXI_MM2S] {
    set target [expr {$first ? [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP${i}_FPD] : [get_bd_intf_pins $m]}]
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Master /$m Slave /zynq_ultra_ps_e_0/S_AXI_HP${i}_FPD \
      intc_ip Auto Clk_xbar Auto Clk_master Auto Clk_slave Auto] $target
    set first 0
  }
  if {[llength [get_bd_nets -quiet -of_objects [get_bd_pins sienna_$i/aresetn]]] == 0} {
    set rst [lindex [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}] 0]
    connect_bd_net [get_bd_pins $rst/peripheral_aresetn] [get_bd_pins sienna_$i/aresetn]
  }
  connect_bd_intf_net [get_bd_intf_pins axi_dma_a_$i/M_AXIS_MM2S] [get_bd_intf_pins sienna_$i/s_axis_a]
  connect_bd_intf_net [get_bd_intf_pins axi_dma_w_$i/M_AXIS_MM2S] [get_bd_intf_pins sienna_$i/s_axis_w]
  connect_bd_intf_net [get_bd_intf_pins sienna_$i/m_axis_out]     [get_bd_intf_pins axi_dma_a_$i/S_AXIS_S2MM]
  connect_bd_net [get_bd_pins axi_dma_a_$i/s2mm_introut] [get_bd_pins irq_concat/In[expr {2 * $i}]]
  connect_bd_net [get_bd_pins sienna_$i/irq]             [get_bd_pins irq_concat/In[expr {2 * $i + 1}]]
}
connect_bd_net [get_bd_pins irq_concat/dout] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

assign_bd_address
validate_bd_design
regenerate_bd_layout
save_bd_design
write_bd_tcl -force $out/sienna_bd_recreate.tcl
set bd_file [get_files sienna_bd.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [glob $prj/sienna.gen/sources_1/bd/sienna_bd/hdl/sienna_bd_wrapper.v]
set_property top sienna_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq_ultra_ps_e_0/Data]] {
  puts [format "== address %-40s %s" [get_property NAME $seg] [get_property OFFSET $seg]]
}
if {$step eq "bd"} {
  puts "== bd done: $prj/sienna.xpr (open it in the GUI to see the diagram)"
  exit 0
}

# ---------------------------------------------------------------------------------------------------------------------------------
# bit: synthesis, implementation, bitstream; the .bit and .hwh under one name, as pynq's Overlay wants them.
generate_target all $bd_file
# SYNTH_STRATEGY / IMPL_STRATEGY (environment, optional): Vivado run strategies, e.g. Flow_PerfOptimized_high and
# Performance_ExplorePostRoutePhysOpt for speed. The synthesis strategy goes on every synthesis run, the IPs' out-of-context runs
# included (the SIENNA core is synthesized in its own, sienna_bd_sienna_0_0_synth_1); unset keeps Vivado's defaults.
if {[info exists ::env(SYNTH_STRATEGY)] && $::env(SYNTH_STRATEGY) ne ""} {
  create_ip_run [get_files $bd_file]
  foreach r [get_runs -filter {IS_SYNTHESIS}] { set_property strategy $::env(SYNTH_STRATEGY) $r }
  puts "== synthesis strategy $::env(SYNTH_STRATEGY) on [llength [get_runs -filter {IS_SYNTHESIS}]] runs"
}
if {[info exists ::env(IMPL_STRATEGY)] && $::env(IMPL_STRATEGY) ne ""} {
  set_property strategy $::env(IMPL_STRATEGY) [get_runs impl_1]
  puts "== implementation strategy $::env(IMPL_STRATEGY)"
}
launch_runs synth_1 -jobs $JOBS
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synthesis failed: see $prj/sienna.runs/synth_1/runme.log" }
launch_runs impl_1 -to_step write_bitstream -jobs $JOBS
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed: see $prj/sienna.runs/impl_1/runme.log" }

open_run impl_1
report_utilization -file $out/rpt/util.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $out/rpt/util_hier.rpt
report_timing_summary -max_paths 20 -file $out/rpt/timing.rpt
report_power -file $out/rpt/power.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]

file mkdir $out/overlay
file copy -force [lindex [glob $prj/sienna.runs/impl_1/*.bit] 0] $out/overlay/sienna.bit
file copy -force [lindex [glob $prj/sienna.gen/sources_1/bd/sienna_bd/hw_handoff/sienna_bd.hwh] 0] $out/overlay/sienna.hwh
puts "== bit done: WNS $wns ns at $CLK_MHZ MHz; $out/overlay/sienna.bit + sienna.hwh (copy both next to the notebook)"
if {$wns < 0} { puts "== WARNING: timing not met (WNS $wns ns): lower CLK_MHZ before using this bitstream" }
