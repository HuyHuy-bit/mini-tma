`default_nettype none
`timescale 1ns/1ns

// Load program memory, data memory and the thread count before asserting start.
module gpu #(
    parameter DATA_MEM_ADDR_BITS = 16,
    parameter DATA_MEM_DATA_BITS = 16,
    parameter DATA_MEM_NUM_CHANNELS = 4,
    parameter PROGRAM_MEM_ADDR_BITS = 8,
    parameter PROGRAM_MEM_DATA_BITS = 16,
    parameter PROGRAM_MEM_NUM_CHANNELS = 1,
    parameter NUM_CORES = 2,
    parameter THREADS_PER_BLOCK = 4,
    parameter SHARED_MEM_ADDR_BITS = 6,
    parameter TMA_SETUP_CYCLES = 0,
    parameter WARPS_PER_CORE = 1
) (
    input wire clk,
    input wire reset,

    // Kernel Execution
    input wire start,
    output wire done,

    // Device Control Register
    input wire device_control_write_enable,
    input wire [DATA_MEM_DATA_BITS-1:0] device_control_data,

    // Program Memory
    output wire [PROGRAM_MEM_NUM_CHANNELS-1:0] program_mem_read_valid,
    output wire [PROGRAM_MEM_ADDR_BITS-1:0] program_mem_read_address [PROGRAM_MEM_NUM_CHANNELS-1:0],
    input wire [PROGRAM_MEM_NUM_CHANNELS-1:0] program_mem_read_ready,
    input wire [PROGRAM_MEM_DATA_BITS-1:0] program_mem_read_data [PROGRAM_MEM_NUM_CHANNELS-1:0],

    // Data Memory
    output wire [DATA_MEM_NUM_CHANNELS-1:0] data_mem_read_valid,
    output wire [DATA_MEM_ADDR_BITS-1:0] data_mem_read_address [DATA_MEM_NUM_CHANNELS-1:0],
    input wire [DATA_MEM_NUM_CHANNELS-1:0] data_mem_read_ready,
    input wire [DATA_MEM_DATA_BITS-1:0] data_mem_read_data [DATA_MEM_NUM_CHANNELS-1:0],
    output wire [DATA_MEM_NUM_CHANNELS-1:0] data_mem_write_valid,
    output wire [DATA_MEM_ADDR_BITS-1:0] data_mem_write_address [DATA_MEM_NUM_CHANNELS-1:0],
    output wire [DATA_MEM_DATA_BITS-1:0] data_mem_write_data [DATA_MEM_NUM_CHANNELS-1:0],
    input wire [DATA_MEM_NUM_CHANNELS-1:0] data_mem_write_ready
);
    wire [DATA_MEM_DATA_BITS-1:0] thread_count;

    // Slots are ordered by core, then warp.
    localparam NUM_SLOTS = NUM_CORES * WARPS_PER_CORE;
    wire [NUM_SLOTS-1:0] slot_start;
    wire [NUM_SLOTS-1:0] slot_reset;
    wire [NUM_SLOTS-1:0] slot_done;
    wire [NUM_SLOTS-1:0][DATA_MEM_DATA_BITS-1:0] slot_block_id;
    wire [NUM_SLOTS-1:0][$clog2(THREADS_PER_BLOCK):0] slot_thread_count;

    // LSU and TMA engine port <> Data Memory Controller Channels
    // Consumers 0..NUM_LSUS-1 are the LSUs (one per core, warp and lane), NUM_LSUS.. are read-only engine ports.
    localparam NUM_LSUS = NUM_SLOTS * THREADS_PER_BLOCK;
    localparam NUM_CONSUMERS = NUM_LSUS + NUM_CORES * THREADS_PER_BLOCK;
    wire [NUM_CONSUMERS-1:0] consumer_read_valid;
    wire [DATA_MEM_ADDR_BITS-1:0] consumer_read_address [NUM_CONSUMERS-1:0];
    reg [NUM_CONSUMERS-1:0] consumer_read_ready;
    reg [DATA_MEM_DATA_BITS-1:0] consumer_read_data [NUM_CONSUMERS-1:0];
    wire [NUM_CONSUMERS-1:0] consumer_write_valid;
    wire [DATA_MEM_ADDR_BITS-1:0] consumer_write_address [NUM_CONSUMERS-1:0];
    wire [DATA_MEM_DATA_BITS-1:0] consumer_write_data [NUM_CONSUMERS-1:0];
    reg [NUM_CONSUMERS-1:0] consumer_write_ready;

    // Fetcher <> Program Memory Controller Channels
    localparam NUM_FETCHERS = NUM_CORES;
    reg [NUM_FETCHERS-1:0] fetcher_read_valid;
    reg [PROGRAM_MEM_ADDR_BITS-1:0] fetcher_read_address [NUM_FETCHERS-1:0];
    reg [NUM_FETCHERS-1:0] fetcher_read_ready;
    reg [PROGRAM_MEM_DATA_BITS-1:0] fetcher_read_data [NUM_FETCHERS-1:0];
    wire [PROGRAM_MEM_ADDR_BITS-1:0] unused_prog_write_addr [NUM_FETCHERS-1:0] = '{default: '0};
    wire [PROGRAM_MEM_DATA_BITS-1:0] unused_prog_write_data [NUM_FETCHERS-1:0] = '{default: '0};

    dcr #(
        .DATA_BITS(DATA_MEM_DATA_BITS)
    ) dcr_instance (
        .clk(clk),
        .reset(reset),

        .device_control_write_enable(device_control_write_enable),
        .device_control_data(device_control_data),
        .thread_count(thread_count)
    );

    controller #(
        .ADDR_BITS(DATA_MEM_ADDR_BITS),
        .DATA_BITS(DATA_MEM_DATA_BITS),
        .NUM_CONSUMERS(NUM_CONSUMERS),
        .NUM_CHANNELS(DATA_MEM_NUM_CHANNELS)
    ) data_memory_controller (
        .clk(clk),
        .reset(reset),

        .consumer_read_valid(consumer_read_valid),
        .consumer_read_address(consumer_read_address),
        .consumer_read_ready(consumer_read_ready),
        .consumer_read_data(consumer_read_data),
        .consumer_write_valid(consumer_write_valid),
        .consumer_write_address(consumer_write_address),
        .consumer_write_data(consumer_write_data),
        .consumer_write_ready(consumer_write_ready),

        .mem_read_valid(data_mem_read_valid),
        .mem_read_address(data_mem_read_address),
        .mem_read_ready(data_mem_read_ready),
        .mem_read_data(data_mem_read_data),
        .mem_write_valid(data_mem_write_valid),
        .mem_write_address(data_mem_write_address),
        .mem_write_data(data_mem_write_data),
        .mem_write_ready(data_mem_write_ready)
    );

    controller #(
        .ADDR_BITS(PROGRAM_MEM_ADDR_BITS),
        .DATA_BITS(PROGRAM_MEM_DATA_BITS),
        .NUM_CONSUMERS(NUM_FETCHERS),
        .NUM_CHANNELS(PROGRAM_MEM_NUM_CHANNELS),
        .WRITE_ENABLE(0)
    ) program_memory_controller (
        .clk(clk),
        .reset(reset),

        .consumer_read_valid(fetcher_read_valid),
        .consumer_read_address(fetcher_read_address),
        .consumer_read_ready(fetcher_read_ready),
        .consumer_read_data(fetcher_read_data),
        .consumer_write_valid({NUM_FETCHERS{1'b0}}),
        .consumer_write_address(unused_prog_write_addr),
        .consumer_write_data(unused_prog_write_data),
        .consumer_write_ready(),

        .mem_read_valid(program_mem_read_valid),
        .mem_read_address(program_mem_read_address),
        .mem_read_ready(program_mem_read_ready),
        .mem_read_data(program_mem_read_data),
        .mem_write_valid(),
        .mem_write_address(),
        .mem_write_data(),
        .mem_write_ready({PROGRAM_MEM_NUM_CHANNELS{1'b0}})
    );

    dispatch #(
        .WARPS_PER_CORE(WARPS_PER_CORE),
        .NUM_CORES(NUM_CORES),
        .THREADS_PER_BLOCK(THREADS_PER_BLOCK),
        .DATA_BITS(DATA_MEM_DATA_BITS)
    ) dispatch_instance (
        .clk(clk),
        .reset(reset),
        .start(start),
        .thread_count(thread_count),
        .slot_done(slot_done),
        .slot_start(slot_start),
        .slot_reset(slot_reset),
        .slot_block_id(slot_block_id),
        .slot_thread_count(slot_thread_count),
        .done(done)
    );

    genvar i;
    generate
        for (i = 0; i < NUM_CORES; i = i + 1) begin : cores
            // Per-core arrays bridge the warp-lane and engine ports to the flattened controller bus.
            localparam CONTEXTS = WARPS_PER_CORE * THREADS_PER_BLOCK;
            localparam FIRST_SLOT = i * WARPS_PER_CORE;
            reg [CONTEXTS-1:0] core_lsu_read_valid;
            reg [DATA_MEM_ADDR_BITS-1:0] core_lsu_read_address [CONTEXTS-1:0];
            reg [CONTEXTS-1:0] core_lsu_read_ready;
            reg [DATA_MEM_DATA_BITS-1:0] core_lsu_read_data [CONTEXTS-1:0];
            reg [CONTEXTS-1:0] core_lsu_write_valid;
            reg [DATA_MEM_ADDR_BITS-1:0] core_lsu_write_address [CONTEXTS-1:0];
            reg [DATA_MEM_DATA_BITS-1:0] core_lsu_write_data [CONTEXTS-1:0];
            reg [CONTEXTS-1:0] core_lsu_write_ready;
            wire [THREADS_PER_BLOCK-1:0] core_tma_read_valid;
            wire [DATA_MEM_ADDR_BITS-1:0] core_tma_read_address [THREADS_PER_BLOCK-1:0];
            reg [THREADS_PER_BLOCK-1:0] core_tma_read_ready;
            reg [DATA_MEM_DATA_BITS-1:0] core_tma_read_data [THREADS_PER_BLOCK-1:0];

            genvar k;
            for (k = 0; k < CONTEXTS; k = k + 1) begin : lsu_bridge
                localparam lsu_index = i * CONTEXTS + k;
                reg lsu_read_valid_reg, lsu_write_valid_reg;
                reg [DATA_MEM_ADDR_BITS-1:0] lsu_read_address_reg, lsu_write_address_reg;
                reg [DATA_MEM_DATA_BITS-1:0] lsu_write_data_reg;

                assign consumer_read_valid[lsu_index] = lsu_read_valid_reg;
                assign consumer_read_address[lsu_index] = lsu_read_address_reg;
                assign consumer_write_valid[lsu_index] = lsu_write_valid_reg;
                assign consumer_write_address[lsu_index] = lsu_write_address_reg;
                assign consumer_write_data[lsu_index] = lsu_write_data_reg;

                always @(posedge clk) begin
                    lsu_read_valid_reg <= core_lsu_read_valid[k];
                    lsu_read_address_reg <= core_lsu_read_address[k];

                    lsu_write_valid_reg <= core_lsu_write_valid[k];
                    lsu_write_address_reg <= core_lsu_write_address[k];
                    lsu_write_data_reg <= core_lsu_write_data[k];

                    core_lsu_read_ready[k] <= consumer_read_ready[lsu_index];
                    core_lsu_read_data[k] <= consumer_read_data[lsu_index];
                    core_lsu_write_ready[k] <= consumer_write_ready[lsu_index];
                end
            end

            genvar j;
            for (j = 0; j < THREADS_PER_BLOCK; j = j + 1) begin : tma_bridge
                localparam tma_index = NUM_LSUS + i * THREADS_PER_BLOCK + j;
                reg tma_read_valid_reg;
                reg [DATA_MEM_ADDR_BITS-1:0] tma_read_address_reg;

                assign consumer_read_valid[tma_index] = tma_read_valid_reg;
                assign consumer_read_address[tma_index] = tma_read_address_reg;
                assign consumer_write_valid[tma_index] = 1'b0;
                assign consumer_write_address[tma_index] = {DATA_MEM_ADDR_BITS{1'b0}};
                assign consumer_write_data[tma_index] = {DATA_MEM_DATA_BITS{1'b0}};

                always @(posedge clk) begin
                    tma_read_valid_reg <= core_tma_read_valid[j];
                    tma_read_address_reg <= core_tma_read_address[j];

                    core_tma_read_ready[j] <= consumer_read_ready[tma_index];
                    core_tma_read_data[j] <= consumer_read_data[tma_index];
                end
            end

            core #(
                .WARPS_PER_CORE(WARPS_PER_CORE),
                .DATA_MEM_ADDR_BITS(DATA_MEM_ADDR_BITS),
                .DATA_MEM_DATA_BITS(DATA_MEM_DATA_BITS),
                .PROGRAM_MEM_ADDR_BITS(PROGRAM_MEM_ADDR_BITS),
                .PROGRAM_MEM_DATA_BITS(PROGRAM_MEM_DATA_BITS),
                .SHARED_MEM_ADDR_BITS(SHARED_MEM_ADDR_BITS),
                .THREADS_PER_BLOCK(THREADS_PER_BLOCK),
                .TMA_SETUP_CYCLES(TMA_SETUP_CYCLES)
            ) core_instance (
                .clk(clk),
                .warp_reset(slot_reset[FIRST_SLOT +: WARPS_PER_CORE]),
                .warp_start(slot_start[FIRST_SLOT +: WARPS_PER_CORE]),
                .warp_done(slot_done[FIRST_SLOT +: WARPS_PER_CORE]),
                .warp_block_id(slot_block_id[FIRST_SLOT +: WARPS_PER_CORE]),
                .warp_thread_count(slot_thread_count[FIRST_SLOT +: WARPS_PER_CORE]),

                .program_mem_read_valid(fetcher_read_valid[i]),
                .program_mem_read_address(fetcher_read_address[i]),
                .program_mem_read_ready(fetcher_read_ready[i]),
                .program_mem_read_data(fetcher_read_data[i]),

                .data_mem_read_valid(core_lsu_read_valid),
                .data_mem_read_address(core_lsu_read_address),
                .data_mem_read_ready(core_lsu_read_ready),
                .data_mem_read_data(core_lsu_read_data),
                .data_mem_write_valid(core_lsu_write_valid),
                .data_mem_write_address(core_lsu_write_address),
                .data_mem_write_data(core_lsu_write_data),
                .data_mem_write_ready(core_lsu_write_ready),

                .tma_mem_read_valid(core_tma_read_valid),
                .tma_mem_read_address(core_tma_read_address),
                .tma_mem_read_ready(core_tma_read_ready),
                .tma_mem_read_data(core_tma_read_data)
            );
        end
    endgenerate
endmodule
