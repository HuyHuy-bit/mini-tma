`default_nettype none
`timescale 1ns/1ns

// One scheduler, fetcher and decoder drive the execution lanes of a block.
module core #(
    parameter DATA_MEM_ADDR_BITS = 16,
    parameter DATA_MEM_DATA_BITS = 16,
    parameter PROGRAM_MEM_ADDR_BITS = 8,
    parameter PROGRAM_MEM_DATA_BITS = 16,
    parameter THREADS_PER_BLOCK = 4,
    parameter SHARED_MEM_ADDR_BITS = 6,
    parameter TMA_SETUP_CYCLES = 0
) (
    input wire clk,
    input wire reset,

    // Kernel Execution
    input wire start,
    output wire done,

    // Block Metadata
    input wire [DATA_MEM_DATA_BITS-1:0] block_id,
    input wire [$clog2(THREADS_PER_BLOCK):0] thread_count,

    // Program Memory
    output reg program_mem_read_valid,
    output reg [PROGRAM_MEM_ADDR_BITS-1:0] program_mem_read_address,
    input reg program_mem_read_ready,
    input reg [PROGRAM_MEM_DATA_BITS-1:0] program_mem_read_data,

    // Data Memory
    output reg [THREADS_PER_BLOCK-1:0] data_mem_read_valid,
    output reg [DATA_MEM_ADDR_BITS-1:0] data_mem_read_address [THREADS_PER_BLOCK-1:0],
    input reg [THREADS_PER_BLOCK-1:0] data_mem_read_ready,
    input reg [DATA_MEM_DATA_BITS-1:0] data_mem_read_data [THREADS_PER_BLOCK-1:0],
    output reg [THREADS_PER_BLOCK-1:0] data_mem_write_valid,
    output reg [DATA_MEM_ADDR_BITS-1:0] data_mem_write_address [THREADS_PER_BLOCK-1:0],
    output reg [DATA_MEM_DATA_BITS-1:0] data_mem_write_data [THREADS_PER_BLOCK-1:0],
    input reg [THREADS_PER_BLOCK-1:0] data_mem_write_ready,

    // Mini-TMA Engine Global Reads
    output wire [THREADS_PER_BLOCK-1:0] tma_mem_read_valid,
    output wire [DATA_MEM_ADDR_BITS-1:0] tma_mem_read_address [THREADS_PER_BLOCK-1:0],
    input reg [THREADS_PER_BLOCK-1:0] tma_mem_read_ready,
    input reg [DATA_MEM_DATA_BITS-1:0] tma_mem_read_data [THREADS_PER_BLOCK-1:0]
);
    // State
    reg [2:0] core_state;
    reg [2:0] fetcher_state;
    reg [15:0] instruction;

    reg [7:0] current_pc;
    wire [7:0] next_pc[THREADS_PER_BLOCK-1:0];
    reg [DATA_MEM_DATA_BITS-1:0] rs[THREADS_PER_BLOCK-1:0];
    reg [DATA_MEM_DATA_BITS-1:0] rt[THREADS_PER_BLOCK-1:0];
    reg [1:0] lsu_state[THREADS_PER_BLOCK-1:0];
    wire [THREADS_PER_BLOCK-1:0] alu_busy;
    reg [DATA_MEM_DATA_BITS-1:0] lsu_out[THREADS_PER_BLOCK-1:0];
    wire [DATA_MEM_DATA_BITS-1:0] alu_out[THREADS_PER_BLOCK-1:0];

    // Per-lane shared memory ports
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
        .instruction(instruction) 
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
        .THREADS_PER_BLOCK(THREADS_PER_BLOCK)
    ) scheduler_instance (
        .clk(clk),
        .reset(reset),
        .start(start),
        .fetcher_state(fetcher_state),
        .core_state(core_state),
        .decoded_mem_read_enable(decoded_mem_read_enable),
        .decoded_mem_write_enable(decoded_mem_write_enable),
        .decoded_ret(decoded_ret),
        .lsu_state(lsu_state),
        .alu_busy(alu_busy),
        .tma_stall(tma_stall),
        .current_pc(current_pc),
        .next_pc(next_pc),
        .done(done)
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
        .SETUP_CYCLES(TMA_SETUP_CYCLES)
    ) tma_instance (
        .clk(clk),
        .reset(reset),
        .core_state(core_state),
        .decoded_tma_cfg(decoded_tma_cfg),
        .decoded_tma_ld(decoded_tma_ld),
        .decoded_tma_wait(decoded_tma_wait),
        .decoded_ret(decoded_ret),
        .decoded_rd_address(decoded_rd_address),
        .decoded_immediate(decoded_immediate),
        .rs(rs[0]),
        .rt(rt[0]),
        .stall(tma_stall),
        .mem_read_valid(tma_mem_read_valid),
        .mem_read_address(tma_mem_read_address),
        .mem_read_ready(tma_mem_read_ready),
        .mem_read_data(tma_mem_read_data),
        .shared_write_valid(tma_shared_write_valid),
        .shared_write_address(tma_shared_write_address),
        .shared_write_data(tma_shared_write_data),
        .shared_write_ready(tma_shared_write_ready)
    );

    genvar i;
    generate
        for (i = 0; i < THREADS_PER_BLOCK; i = i + 1) begin : threads
            assign shared_write_valid[i] = lsu_shared_write_valid[i] | tma_shared_write_valid[i];
            assign shared_write_address[i] = lsu_shared_write_valid[i] ? lsu_shared_write_address[i] : tma_shared_write_address[i];
            assign shared_write_data[i] = lsu_shared_write_valid[i] ? lsu_shared_write_data[i] : tma_shared_write_data[i];
            assign lsu_shared_write_ready[i] = shared_write_ready[i] & lsu_shared_write_valid[i];
            assign tma_shared_write_ready[i] = shared_write_ready[i] & ~lsu_shared_write_valid[i];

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

            lsu #(
                .ADDR_BITS(DATA_MEM_ADDR_BITS),
                .DATA_BITS(DATA_MEM_DATA_BITS),
                .SHARED_ADDR_BITS(SHARED_MEM_ADDR_BITS)
            ) lsu_instance (
                .clk(clk),
                .reset(reset),
                .enable(i < thread_count),
                .core_state(core_state),
                .decoded_mem_read_enable(decoded_mem_read_enable),
                .decoded_mem_write_enable(decoded_mem_write_enable),
                .decoded_mem_shared(decoded_mem_shared),
                .shared_read_valid(shared_read_valid[i]),
                .shared_read_address(shared_read_address[i]),
                .shared_read_ready(shared_read_ready[i]),
                .shared_read_data(shared_read_data[i]),
                .shared_write_valid(lsu_shared_write_valid[i]),
                .shared_write_address(lsu_shared_write_address[i]),
                .shared_write_data(lsu_shared_write_data[i]),
                .shared_write_ready(lsu_shared_write_ready[i]),
                .mem_read_valid(data_mem_read_valid[i]),
                .mem_read_address(data_mem_read_address[i]),
                .mem_read_ready(data_mem_read_ready[i]),
                .mem_read_data(data_mem_read_data[i]),
                .mem_write_valid(data_mem_write_valid[i]),
                .mem_write_address(data_mem_write_address[i]),
                .mem_write_data(data_mem_write_data[i]),
                .mem_write_ready(data_mem_write_ready[i]),
                .rs(rs[i]),
                .rt(rt[i]),
                .lsu_state(lsu_state[i]),
                .lsu_out(lsu_out[i])
            );

            registers #(
                .THREADS_PER_BLOCK(THREADS_PER_BLOCK),
                .THREAD_ID(i),
                .DATA_BITS(DATA_MEM_DATA_BITS)
            ) register_instance (
                .clk(clk),
                .reset(reset),
                .enable(i < thread_count),
                .block_id(block_id),
                .core_state(core_state),
                .decoded_reg_write_enable(decoded_reg_write_enable),
                .decoded_reg_input_mux(decoded_reg_input_mux),
                .decoded_rd_address(decoded_rd_address),
                .decoded_rs_address(decoded_rs_address),
                .decoded_rt_address(decoded_rt_address),
                .decoded_immediate(decoded_immediate),
                .alu_out(alu_out[i]),
                .lsu_out(lsu_out[i]),
                .rs(rs[i]),
                .rt(rt[i])
            );

            pc #(
                .DATA_MEM_DATA_BITS(DATA_MEM_DATA_BITS),
                .PROGRAM_MEM_ADDR_BITS(PROGRAM_MEM_ADDR_BITS)
            ) pc_instance (
                .clk(clk),
                .reset(reset),
                .enable(i < thread_count),
                .core_state(core_state),
                .decoded_nzp(decoded_nzp),
                .decoded_immediate(decoded_immediate),
                .decoded_nzp_write_enable(decoded_nzp_write_enable),
                .decoded_pc_mux(decoded_pc_mux),
                .alu_out(alu_out[i]),
                .current_pc(current_pc),
                .next_pc(next_pc[i])
            );
        end
    endgenerate
endmodule
