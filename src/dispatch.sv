`default_nettype none
`timescale 1ns/1ns

// Assign blocks to available warp slots and count completed blocks.
module dispatch #(
    parameter NUM_CORES = 2,
    parameter THREADS_PER_BLOCK = 4,
    parameter DATA_BITS = 16,
    parameter WARPS_PER_CORE = 1,
    localparam NUM_SLOTS = NUM_CORES * WARPS_PER_CORE
) (
    input wire clk,
    input wire reset,
    input wire start,

    // Kernel Metadata
    input wire [DATA_BITS-1:0] thread_count,

    // Warp Slots
    input wire [NUM_SLOTS-1:0] slot_done,
    output reg [NUM_SLOTS-1:0] slot_start,
    output reg [NUM_SLOTS-1:0] slot_reset,
    output reg [NUM_SLOTS-1:0][DATA_BITS-1:0] slot_block_id,
    output reg [NUM_SLOTS-1:0][$clog2(THREADS_PER_BLOCK):0] slot_thread_count,

    output reg done
);
    wire [DATA_BITS-1:0] total_blocks;
    assign total_blocks = (thread_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    reg [DATA_BITS-1:0] blocks_dispatched;
    reg [DATA_BITS-1:0] blocks_done;
    reg start_execution;

    always @(posedge clk) begin
        if (reset) begin
            done <= 0;
            blocks_dispatched = 0;
            blocks_done = 0;
            start_execution <= 0;

            for (int i = 0; i < NUM_SLOTS; i++) begin
                slot_start[i] <= 0;
                slot_reset[i] <= 1;
                slot_block_id[i] <= 0;
                slot_thread_count[i] <= THREADS_PER_BLOCK;
            end
        end else if (start) begin    
            // Latch the launch on the first clock edge with start asserted.
            if (!start_execution) begin 
                start_execution <= 1;
                slot_reset <= '1;
            end

            if (blocks_done == total_blocks) begin 
                done <= 1;
            end

            for (int i = 0; i < NUM_SLOTS; i++) begin
                if (slot_reset[i]) begin
                    slot_reset[i] <= 0;

                    if (blocks_dispatched < total_blocks) begin 
                        slot_start[i] <= 1;
                        slot_block_id[i] <= blocks_dispatched;
                        slot_thread_count[i] <= (blocks_dispatched == total_blocks - 1)
                            ? thread_count - (blocks_dispatched * THREADS_PER_BLOCK)
                            : THREADS_PER_BLOCK;

                        blocks_dispatched = blocks_dispatched + 1;
                    end
                end
            end

            for (int i = 0; i < NUM_SLOTS; i++) begin
                if (slot_start[i] && slot_done[i]) begin
                    slot_reset[i] <= 1;
                    slot_start[i] <= 0;
                    blocks_done = blocks_done + 1;
                end
            end
        end
    end
endmodule
