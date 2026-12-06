`default_nettype none
`timescale 1ns/1ns

// All lanes in a block advance through the same instruction together.
module scheduler #(
    parameter THREADS_PER_BLOCK = 4,
    parameter WARPS_PER_CORE = 1,
    localparam WARP_BITS = (WARPS_PER_CORE > 1) ? $clog2(WARPS_PER_CORE) : 1
) (
    input wire clk,
    input wire reset,
    input wire [WARPS_PER_CORE-1:0] warp_start,
    input wire [WARPS_PER_CORE-1:0] warp_reset,
    
    input reg decoded_ret,

    // Memory Access State
    input reg [2:0] fetcher_state,
    input wire [WARPS_PER_CORE-1:0] warp_lsu_busy,
    input wire [WARPS_PER_CORE-1:0] warp_tma_blocked,
    input reg [THREADS_PER_BLOCK-1:0] alu_busy,
    input wire tma_stall,

    // Current & Next PC
    output reg [WARPS_PER_CORE-1:0][7:0] warp_pc,
    input wire [WARPS_PER_CORE-1:0][7:0] warp_next_pc,

    output reg [WARP_BITS-1:0] active_warp,
    output wire park_active,
    output wire resuming,
    output reg [2:0] core_state,
    output reg [WARPS_PER_CORE-1:0] warp_done
);
    localparam IDLE = 3'b000,
        FETCH = 3'b001,
        DECODE = 3'b010,
        REQUEST = 3'b011,
        WAIT = 3'b100,
        EXECUTE = 3'b101,
        UPDATE = 3'b110,
        DONE = 3'b111;

    // Left subtrees contain the lower-numbered slots.
    wire [2*WARPS_PER_CORE-1:1] runnable;
    wire [WARP_BITS-1:0] first_runnable [2*WARPS_PER_CORE-1:1];
    reg [WARPS_PER_CORE-1:0] parked;
    wire units_ready = !(|alu_busy) && !tma_stall;
    wire active_lsu_busy = warp_lsu_busy[active_warp];
    // A warp waiting on its loads or on the engine yields; neither leaves it runnable, so the pick is another warp.
    assign park_active = WARPS_PER_CORE > 1 && core_state == WAIT && !(|alu_busy)
        && (active_lsu_busy || tma_stall) && runnable[1];
    assign resuming = parked[active_warp];
    wire [2:0] selected_state = parked[first_runnable[1]] ? DECODE : FETCH;
    for (genvar node = 1; node < WARPS_PER_CORE; node++) begin : warp_select
        assign runnable[node] = runnable[2*node] | runnable[2*node+1];
        assign first_runnable[node] = runnable[2*node] ? first_runnable[2*node] : first_runnable[2*node+1];
    end
    for (genvar w = 0; w < WARPS_PER_CORE; w++) begin : warp_context
        wire selected = active_warp == WARP_BITS'(w);
        assign runnable[WARPS_PER_CORE+w] = warp_start[w] && !warp_done[w] && !warp_lsu_busy[w]
            && !warp_tma_blocked[w];
        assign first_runnable[WARPS_PER_CORE+w] = WARP_BITS'(w);

        always @(posedge clk) begin
            if (warp_reset[w]) begin
                warp_pc[w] <= 0;
                warp_done[w] <= 0;
                parked[w] <= 0;
            end else if (selected && park_active) begin
                parked[w] <= 1;
            end else if (selected && core_state == UPDATE) begin
                parked[w] <= 0;
                if (decoded_ret) begin
                    warp_done[w] <= 1;
                end else begin
                    warp_pc[w] <= warp_next_pc[w];
                end
            end
        end
    end

    always @(posedge clk) begin 
        if (reset) begin
            active_warp <= 0;
            core_state <= IDLE;
        end else begin 
            case (core_state)
                IDLE, DONE: begin
                    if (runnable[1]) begin
                        active_warp <= first_runnable[1];
                        core_state <= selected_state;
                    end
                end
                FETCH: begin 
                    if (fetcher_state == 3'b010) begin 
                        core_state <= DECODE;
                    end
                end
                DECODE: begin
                    // Parked LSUs hold the completed transaction until UPDATE.
                    core_state <= resuming ? EXECUTE : REQUEST;
                end
                REQUEST: begin 
                    core_state <= WAIT;
                end
                WAIT: begin
                    if (park_active) begin
                        active_warp <= first_runnable[1];
                        core_state <= selected_state;
                    end else if (units_ready && !active_lsu_busy) begin
                        core_state <= EXECUTE;
                    end
                end
                EXECUTE: begin
                    core_state <= UPDATE;
                end
                UPDATE: begin 
                    core_state <= decoded_ret ? DONE : FETCH;
                end
            endcase
        end
    end
endmodule
