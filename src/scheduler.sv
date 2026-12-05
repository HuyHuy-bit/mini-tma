`default_nettype none
`timescale 1ns/1ns

// All lanes in a block advance through the same instruction together.
module scheduler #(
    parameter THREADS_PER_BLOCK = 4
) (
    input wire clk,
    input wire reset,
    input wire start,
    
    input reg decoded_mem_read_enable,
    input reg decoded_mem_write_enable,
    input reg decoded_ret,

    // Memory Access State
    input reg [2:0] fetcher_state,
    input reg [1:0] lsu_state [THREADS_PER_BLOCK-1:0],
    input reg [THREADS_PER_BLOCK-1:0] alu_busy,
    input wire tma_stall,

    // Current & Next PC
    output reg [7:0] current_pc,
    input reg [7:0] next_pc [THREADS_PER_BLOCK-1:0],

    output reg [2:0] core_state,
    output reg done
);
    localparam IDLE = 3'b000,
        FETCH = 3'b001,
        DECODE = 3'b010,
        REQUEST = 3'b011,
        WAIT = 3'b100,
        EXECUTE = 3'b101,
        UPDATE = 3'b110,
        DONE = 3'b111;
    
    always @(posedge clk) begin 
        if (reset) begin
            current_pc <= 0;
            core_state <= IDLE;
            done <= 0;
        end else begin 
            case (core_state)
                IDLE: begin
                    if (start) begin 
                        core_state <= FETCH;
                    end
                end
                FETCH: begin 
                    if (fetcher_state == 3'b010) begin 
                        core_state <= DECODE;
                    end
                end
                DECODE: begin
                    core_state <= REQUEST;
                end
                REQUEST: begin 
                    core_state <= WAIT;
                end
                WAIT: begin
                    reg any_lane_busy;
                    any_lane_busy = 1'b0;
                    for (int i = 0; i < THREADS_PER_BLOCK; i++) begin
                        if (lsu_state[i] == 2'b01 || lsu_state[i] == 2'b10 || alu_busy[i]) begin
                            any_lane_busy = 1'b1;
                            break;
                        end
                    end

                    if (!any_lane_busy && !tma_stall) begin
                        core_state <= EXECUTE;
                    end
                end
                EXECUTE: begin
                    core_state <= UPDATE;
                end
                UPDATE: begin 
                    if (decoded_ret) begin 
                        done <= 1;
                        core_state <= DONE;
                    end else begin 
                        // The last lane supplies the shared PC, so branches must converge.
                        current_pc <= next_pc[THREADS_PER_BLOCK-1];

                        core_state <= FETCH;
                    end
                end
                DONE: begin 
                end
            endcase
        end
    end
endmodule
