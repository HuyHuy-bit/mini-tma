`default_nettype none
`timescale 1ns/1ns

// The execution lanes are shared by resident warps, one block per warp.
module core #(
    parameter DATA_MEM_ADDR_BITS = 16,
    parameter DATA_MEM_DATA_BITS = 16,
    parameter PROGRAM_MEM_ADDR_BITS = 8,
    parameter PROGRAM_MEM_DATA_BITS = 16,
    parameter THREADS_PER_BLOCK = 4,
    parameter SHARED_MEM_ADDR_BITS = 6,
    parameter TMA_SETUP_CYCLES = 0,
    parameter WARPS_PER_CORE = 1
) (
    input wire clk,

    // Kernel Execution
    input wire [WARPS_PER_CORE-1:0] warp_start,
    input wire [WARPS_PER_CORE-1:0] warp_reset,
    output wire [WARPS_PER_CORE-1:0] warp_done,

    // Block Metadata
    input wire [WARPS_PER_CORE-1:0][DATA_MEM_DATA_BITS-1:0] warp_block_id,
    input wire [WARPS_PER_CORE-1:0][$clog2(THREADS_PER_BLOCK):0] warp_thread_count,

    // Program Memory
    output reg program_mem_read_valid,
    output reg [PROGRAM_MEM_ADDR_BITS-1:0] program_mem_read_address,
    input reg program_mem_read_ready,
    input reg [PROGRAM_MEM_DATA_BITS-1:0] program_mem_read_data,

    // Data Memory, one port per warp and lane (index w * THREADS_PER_BLOCK + lane)
    output reg [WARPS_PER_CORE*THREADS_PER_BLOCK-1:0] data_mem_read_valid,
    output reg [DATA_MEM_ADDR_BITS-1:0] data_mem_read_address [WARPS_PER_CORE*THREADS_PER_BLOCK-1:0],
    input reg [WARPS_PER_CORE*THREADS_PER_BLOCK-1:0] data_mem_read_ready,
    input reg [DATA_MEM_DATA_BITS-1:0] data_mem_read_data [WARPS_PER_CORE*THREADS_PER_BLOCK-1:0],
    output reg [WARPS_PER_CORE*THREADS_PER_BLOCK-1:0] data_mem_write_valid,
    output reg [DATA_MEM_ADDR_BITS-1:0] data_mem_write_address [WARPS_PER_CORE*THREADS_PER_BLOCK-1:0],
    output reg [DATA_MEM_DATA_BITS-1:0] data_mem_write_data [WARPS_PER_CORE*THREADS_PER_BLOCK-1:0],
    input reg [WARPS_PER_CORE*THREADS_PER_BLOCK-1:0] data_mem_write_ready,

    // Mini-TMA Engine Global Reads
    output wire [THREADS_PER_BLOCK-1:0] tma_mem_read_valid,
    output wire [DATA_MEM_ADDR_BITS-1:0] tma_mem_read_address [THREADS_PER_BLOCK-1:0],
    input reg [THREADS_PER_BLOCK-1:0] tma_mem_read_ready,
    input reg [DATA_MEM_DATA_BITS-1:0] tma_mem_read_data [THREADS_PER_BLOCK-1:0]
);
    if (WARPS_PER_CORE < 1 || (WARPS_PER_CORE & (WARPS_PER_CORE - 1)) != 0
            || $clog2(WARPS_PER_CORE) > SHARED_MEM_ADDR_BITS) begin : invalid_warp_count
        // Fail elaboration for an unsupported slot count.
        WARPS_PER_CORE_must_be_a_power_of_two_and_fit_shared_memory invalid_parameter();
    end

    // State
    reg [2:0] core_state;
    reg [2:0] fetcher_state;
    wire [15:0] fetched_instruction, instruction;

    localparam WARP_BITS = (WARPS_PER_CORE > 1) ? $clog2(WARPS_PER_CORE) : 1;
    wire reset = &warp_reset;
    wire [WARP_BITS-1:0] active_warp;
    wire park_active, resuming;
    wire [WARPS_PER_CORE-1:0][7:0] warp_pc;
    wire [WARPS_PER_CORE-1:0][7:0] warp_next_pc;
    wire [7:0] current_pc = warp_pc[active_warp];
    wire [$clog2(THREADS_PER_BLOCK):0] thread_count = warp_thread_count[active_warp];

    wire [THREADS_PER_BLOCK-1:0] alu_busy;
    wire [DATA_MEM_DATA_BITS-1:0] alu_out[THREADS_PER_BLOCK-1:0];

    // The active warp's lane values
    wire [DATA_MEM_DATA_BITS-1:0] rs[THREADS_PER_BLOCK-1:0];
    wire [DATA_MEM_DATA_BITS-1:0] rt[THREADS_PER_BLOCK-1:0];
    wire [THREADS_PER_BLOCK-1:0] lane_lsu_busy [WARPS_PER_CORE-1:0];
    wire [WARPS_PER_CORE-1:0] warp_lsu_busy;
    for (genvar w = 0; w < WARPS_PER_CORE; w++) begin : memory_status
        assign warp_lsu_busy[w] = |lane_lsu_busy[w];
    end

    // Per-lane shared memory ports
    localparam SHARED_OFFSET_BITS = SHARED_MEM_ADDR_BITS - $clog2(WARPS_PER_CORE);
    localparam [SHARED_MEM_ADDR_BITS-1:0] SHARED_OFFSET_MASK =
        {SHARED_MEM_ADDR_BITS{1'b1}} >> $clog2(WARPS_PER_CORE);
    wire [WARP_BITS-1:0] shared_owner;
    wire [SHARED_MEM_ADDR_BITS-1:0] shared_base = SHARED_MEM_ADDR_BITS'(shared_owner) << SHARED_OFFSET_BITS;
    wire [THREADS_PER_BLOCK-1:0] shared_read_valid;
    wire [SHARED_MEM_ADDR_BITS-1:0] shared_read_address [THREADS_PER_BLOCK-1:0];
    wire [THREADS_PER_BLOCK-1:0] shared_read_ready;
    wire [DATA_MEM_DATA_BITS-1:0] shared_read_data [THREADS_PER_BLOCK-1:0];
    wire [THREADS_PER_BLOCK-1:0] shared_write_valid;
    wire [SHARED_MEM_ADDR_BITS-1:0] shared_write_address [THREADS_PER_BLOCK-1:0];
    wire [DATA_MEM_DATA_BITS-1:0] shared_write_data [THREADS_PER_BLOCK-1:0];
    wire [THREADS_PER_BLOCK-1:0] shared_write_ready;

    // Each lane's write port is shared by its LSU (priority) and the TMA engine port
    wire [THREADS_PER_BLOCK-1:0] lsu_shared_write_valid;
    wire [SHARED_MEM_ADDR_BITS-1:0] lsu_shared_write_address [THREADS_PER_BLOCK-1:0];
    wire [DATA_MEM_DATA_BITS-1:0] lsu_shared_write_data [THREADS_PER_BLOCK-1:0];
    wire [THREADS_PER_BLOCK-1:0] lsu_shared_write_ready;
    wire [THREADS_PER_BLOCK-1:0] tma_shared_write_valid;
    wire [SHARED_MEM_ADDR_BITS-1:0] tma_shared_write_address [THREADS_PER_BLOCK-1:0];
    wire [DATA_MEM_DATA_BITS-1:0] tma_shared_write_data [THREADS_PER_BLOCK-1:0];
    wire [THREADS_PER_BLOCK-1:0] tma_shared_write_ready;
    wire tma_stall;
    wire [WARPS_PER_CORE-1:0] warp_tma_blocked;
    // A copy lands in the issuing warp's shared partition.
    wire [SHARED_MEM_ADDR_BITS-1:0] tma_dst = (SHARED_MEM_ADDR_BITS'(active_warp) << SHARED_OFFSET_BITS)
        | (rt[0][SHARED_MEM_ADDR_BITS-1:0] & SHARED_OFFSET_MASK);

    // Decoded Instruction Signals
    reg [3:0] decoded_rd_address;
    reg [3:0] decoded_rs_address;
    reg [3:0] decoded_rt_address;
    reg [2:0] decoded_nzp;
    reg [7:0] decoded_immediate;

    // Decoded Control Signals
    reg decoded_reg_write_enable;
    reg decoded_mem_read_enable;
    reg decoded_mem_write_enable;
    reg decoded_mem_shared;
    reg decoded_nzp_write_enable;
    reg [1:0] decoded_reg_input_mux;
    reg [1:0] decoded_alu_arithmetic_mux;
    reg decoded_alu_output_mux;
    reg decoded_pc_mux;
    reg decoded_ret;
    reg decoded_tma_cfg;
    reg decoded_tma_ld;
    reg decoded_tma_wait;

    if (WARPS_PER_CORE > 1) begin : warp_switch
        reg [15:0] saved_instruction [WARPS_PER_CORE-1:0];
        reg [WARP_BITS-1:0] shared_warp;
        always @(posedge clk) begin
            if (park_active) begin
                saved_instruction[active_warp] <= fetched_instruction;
            end
            // Shared memory acknowledges before another warp can reach REQUEST.
            if (reset) begin
                shared_warp <= 0;
            end else if (core_state == 3'b011 && decoded_mem_shared) begin
                shared_warp <= active_warp;
            end
        end
        assign instruction = resuming ? saved_instruction[active_warp] : fetched_instruction;
        assign shared_owner = shared_warp;
    end else begin
        assign instruction = fetched_instruction;
        assign shared_owner = 0;
    end

    fetcher #(
        .PROGRAM_MEM_ADDR_BITS(PROGRAM_MEM_ADDR_BITS),
        .PROGRAM_MEM_DATA_BITS(PROGRAM_MEM_DATA_BITS)
    ) fetcher_instance (
        .clk(clk),
        .reset(reset),
        .core_state(core_state),
        .current_pc(current_pc),
        .mem_read_valid(program_mem_read_valid),
        .mem_read_address(program_mem_read_address),
        .mem_read_ready(program_mem_read_ready),
        .mem_read_data(program_mem_read_data),
        .fetcher_state(fetcher_state),
        .instruction(fetched_instruction)
    );

    decoder decoder_instance (
        .clk(clk),
        .reset(reset),
        .core_state(core_state),
        .instruction(instruction),
        .decoded_rd_address(decoded_rd_address),
        .decoded_rs_address(decoded_rs_address),
        .decoded_rt_address(decoded_rt_address),
        .decoded_nzp(decoded_nzp),
        .decoded_immediate(decoded_immediate),
        .decoded_reg_write_enable(decoded_reg_write_enable),
        .decoded_mem_read_enable(decoded_mem_read_enable),
        .decoded_mem_write_enable(decoded_mem_write_enable),
        .decoded_mem_shared(decoded_mem_shared),
        .decoded_nzp_write_enable(decoded_nzp_write_enable),
        .decoded_reg_input_mux(decoded_reg_input_mux),
        .decoded_alu_arithmetic_mux(decoded_alu_arithmetic_mux),
        .decoded_alu_output_mux(decoded_alu_output_mux),
        .decoded_pc_mux(decoded_pc_mux),
        .decoded_ret(decoded_ret),
        .decoded_tma_cfg(decoded_tma_cfg),
        .decoded_tma_ld(decoded_tma_ld),
        .decoded_tma_wait(decoded_tma_wait)
    );

    scheduler #(
        .THREADS_PER_BLOCK(THREADS_PER_BLOCK),
        .WARPS_PER_CORE(WARPS_PER_CORE)
    ) scheduler_instance (
        .clk(clk),
        .reset(reset),
        .warp_start(warp_start),
        .warp_reset(warp_reset),
        .fetcher_state(fetcher_state),
        .core_state(core_state),
        .decoded_ret(decoded_ret),
        .warp_lsu_busy(warp_lsu_busy),
        .warp_tma_blocked(warp_tma_blocked),
        .alu_busy(alu_busy),
        .tma_stall(tma_stall),
        .warp_pc(warp_pc),
        .warp_next_pc(warp_next_pc),
        .active_warp(active_warp),
        .park_active(park_active),
        .resuming(resuming),
        .warp_done(warp_done)
    );

    shared_memory #(
        .ADDR_BITS(SHARED_MEM_ADDR_BITS),
        .DATA_BITS(DATA_MEM_DATA_BITS),
        .NUM_CHANNELS(THREADS_PER_BLOCK)
    ) shared_memory_instance (
        .clk(clk),
        .mem_read_valid(shared_read_valid),
        .mem_read_address(shared_read_address),
        .mem_read_ready(shared_read_ready),
        .mem_read_data(shared_read_data),
        .mem_write_valid(shared_write_valid),
        .mem_write_address(shared_write_address),
        .mem_write_data(shared_write_data),
        .mem_write_ready(shared_write_ready)
    );

    tma #(
        .ADDR_BITS(DATA_MEM_ADDR_BITS),
        .DATA_BITS(DATA_MEM_DATA_BITS),
        .SHARED_ADDR_BITS(SHARED_MEM_ADDR_BITS),
        .NUM_PORTS(THREADS_PER_BLOCK),
        .SETUP_CYCLES(TMA_SETUP_CYCLES),
        .WARPS(WARPS_PER_CORE)
    ) tma_instance (
        .clk(clk),
        .reset(reset),
        .warp(active_warp),
        .core_state(core_state),
        .decoded_tma_cfg(decoded_tma_cfg),
        .decoded_tma_ld(decoded_tma_ld),
        .decoded_tma_wait(decoded_tma_wait),
        .decoded_ret(decoded_ret),
        .decoded_rd_address(decoded_rd_address),
        .decoded_immediate(decoded_immediate),
        .rs(rs[0]),
        .rt(DATA_MEM_DATA_BITS'(tma_dst)),
        .stall(tma_stall),
        .warp_blocked(warp_tma_blocked),
        .mem_read_valid(tma_mem_read_valid),
        .mem_read_address(tma_mem_read_address),
        .mem_read_ready(tma_mem_read_ready),
        .mem_read_data(tma_mem_read_data),
        .shared_write_valid(tma_shared_write_valid),
        .shared_write_address(tma_shared_write_address),
        .shared_write_data(tma_shared_write_data),
        .shared_write_ready(tma_shared_write_ready)
    );

    genvar i, w;
    generate
        for (i = 0; i < THREADS_PER_BLOCK; i = i + 1) begin : threads
            wire [DATA_MEM_DATA_BITS-1:0] ctx_rs [WARPS_PER_CORE-1:0];
            wire [DATA_MEM_DATA_BITS-1:0] ctx_rt [WARPS_PER_CORE-1:0];
            wire [1:0] ctx_lsu_state [WARPS_PER_CORE-1:0];
            wire [WARPS_PER_CORE-1:0] ctx_shared_read_valid;
            wire [SHARED_MEM_ADDR_BITS-1:0] ctx_shared_read_address [WARPS_PER_CORE-1:0];
            wire [WARPS_PER_CORE-1:0] ctx_shared_write_valid;
            wire [SHARED_MEM_ADDR_BITS-1:0] ctx_shared_write_address [WARPS_PER_CORE-1:0];
            wire [DATA_MEM_DATA_BITS-1:0] ctx_shared_write_data [WARPS_PER_CORE-1:0];

            assign shared_write_valid[i] = lsu_shared_write_valid[i] | tma_shared_write_valid[i];
            assign shared_write_address[i] = lsu_shared_write_valid[i] ? lsu_shared_write_address[i] : tma_shared_write_address[i];
            assign shared_write_data[i] = lsu_shared_write_valid[i] ? lsu_shared_write_data[i] : tma_shared_write_data[i];
            assign lsu_shared_write_ready[i] = shared_write_ready[i] & lsu_shared_write_valid[i];
            assign tma_shared_write_ready[i] = shared_write_ready[i] & ~lsu_shared_write_valid[i];

            // The slot supplies the high shared-address bits, even for a one-word partition.
            assign shared_read_valid[i] = ctx_shared_read_valid[shared_owner];
            assign shared_read_address[i] = shared_base | (ctx_shared_read_address[shared_owner] & SHARED_OFFSET_MASK);
            assign lsu_shared_write_valid[i] = ctx_shared_write_valid[shared_owner];
            assign lsu_shared_write_address[i] = shared_base | (ctx_shared_write_address[shared_owner] & SHARED_OFFSET_MASK);
            assign lsu_shared_write_data[i] = ctx_shared_write_data[shared_owner];

            assign rs[i] = ctx_rs[active_warp];
            assign rt[i] = ctx_rt[active_warp];

            alu #(
                .DATA_BITS(DATA_MEM_DATA_BITS)
            ) alu_instance (
                .clk(clk),
                .reset(reset),
                .enable(i < thread_count),
                .core_state(core_state),
                .decoded_alu_arithmetic_mux(decoded_alu_arithmetic_mux),
                .decoded_alu_output_mux(decoded_alu_output_mux),
                .rs(rs[i]),
                .rt(rt[i]),
                .alu_out(alu_out[i]),
                .busy(alu_busy[i])
            );

            for (w = 0; w < WARPS_PER_CORE; w = w + 1) begin : warps
                localparam k = w * THREADS_PER_BLOCK + i;
                wire selected = active_warp == WARP_BITS'(w);
                wire owns_shared = shared_owner == WARP_BITS'(w);
                assign lane_lsu_busy[w][i] = ctx_lsu_state[w] == 2'b01 || ctx_lsu_state[w] == 2'b10;
                wire [2:0] warp_state = selected ? core_state : 3'b000;
                wire enabled = i < warp_thread_count[w];
                wire [DATA_MEM_DATA_BITS-1:0] lsu_out;
                wire [7:0] next_pc;

                // The last physical lane supplies the next PC for its warp.
                if (i == THREADS_PER_BLOCK - 1) begin : pc_writeback
                    assign warp_next_pc[w] = next_pc;
                end

                lsu #(
                    .ADDR_BITS(DATA_MEM_ADDR_BITS),
                    .DATA_BITS(DATA_MEM_DATA_BITS),
                    .SHARED_ADDR_BITS(SHARED_MEM_ADDR_BITS)
                ) lsu_instance (
                    .clk(clk),
                    .reset(warp_reset[w]),
                    .enable(enabled),
                    .core_state(warp_state),
                    .decoded_mem_read_enable(decoded_mem_read_enable),
                    .decoded_mem_write_enable(decoded_mem_write_enable),
                    .decoded_mem_shared(decoded_mem_shared),
                    .shared_read_valid(ctx_shared_read_valid[w]),
                    .shared_read_address(ctx_shared_read_address[w]),
                    .shared_read_ready(owns_shared & shared_read_ready[i]),
                    .shared_read_data(shared_read_data[i]),
                    .shared_write_valid(ctx_shared_write_valid[w]),
                    .shared_write_address(ctx_shared_write_address[w]),
                    .shared_write_data(ctx_shared_write_data[w]),
                    .shared_write_ready(owns_shared & lsu_shared_write_ready[i]),
                    .mem_read_valid(data_mem_read_valid[k]),
                    .mem_read_address(data_mem_read_address[k]),
                    .mem_read_ready(data_mem_read_ready[k]),
                    .mem_read_data(data_mem_read_data[k]),
                    .mem_write_valid(data_mem_write_valid[k]),
                    .mem_write_address(data_mem_write_address[k]),
                    .mem_write_data(data_mem_write_data[k]),
                    .mem_write_ready(data_mem_write_ready[k]),
                    .rs(ctx_rs[w]),
                    .rt(ctx_rt[w]),
                    .lsu_state(ctx_lsu_state[w]),
                    .lsu_out(lsu_out)
                );

                registers #(
                    .THREADS_PER_BLOCK(THREADS_PER_BLOCK),
                    .THREAD_ID(i),
                    .DATA_BITS(DATA_MEM_DATA_BITS)
                ) register_instance (
                    .clk(clk),
                    .reset(warp_reset[w]),
                    .enable(enabled),
                    .block_id(warp_block_id[w]),
                    .core_state(warp_state),
                    .decoded_reg_write_enable(decoded_reg_write_enable),
                    .decoded_reg_input_mux(decoded_reg_input_mux),
                    .decoded_rd_address(decoded_rd_address),
                    .decoded_rs_address(decoded_rs_address),
                    .decoded_rt_address(decoded_rt_address),
                    .decoded_immediate(decoded_immediate),
                    .alu_out(alu_out[i]),
                    .lsu_out(lsu_out),
                    .rs(ctx_rs[w]),
                    .rt(ctx_rt[w])
                );

                pc #(
                    .DATA_MEM_DATA_BITS(DATA_MEM_DATA_BITS),
                    .PROGRAM_MEM_ADDR_BITS(PROGRAM_MEM_ADDR_BITS)
                ) pc_instance (
                    .clk(clk),
                    .reset(warp_reset[w]),
                    .enable(enabled),
                    .core_state(warp_state),
                    .decoded_nzp(decoded_nzp),
                    .decoded_immediate(decoded_immediate),
                    .decoded_nzp_write_enable(decoded_nzp_write_enable),
                    .decoded_pc_mux(decoded_pc_mux),
                    .alu_out(alu_out[i]),
                    .current_pc(warp_pc[w]),
                    .next_pc(next_pc)
                );
            end
        end
    endgenerate
endmodule
