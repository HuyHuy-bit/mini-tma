`default_nettype none
`timescale 1ns/1ns

// Save comparison flags and supply the candidate next PC.
module pc #(
    parameter PROGRAM_MEM_ADDR_BITS = 8
) (
    input wire clk,
    input wire reset,
    input wire enable,

    input reg [2:0] core_state,

    input reg [2:0] decoded_nzp,
    input reg [7:0] decoded_immediate,
    input reg decoded_nzp_write_enable,
    input reg decoded_pc_mux,

    input wire [2:0] alu_nzp,

    input reg [PROGRAM_MEM_ADDR_BITS-1:0] current_pc,
    output reg [PROGRAM_MEM_ADDR_BITS-1:0] next_pc
);
    reg [2:0] nzp;

    always @(posedge clk) begin
        if (reset) begin
            nzp <= 3'b0;
            next_pc <= 0;
        end else if (enable) begin
            if (core_state == 3'b101) begin // EXECUTE
                if (decoded_pc_mux && (nzp & decoded_nzp) != 3'b0) begin
                    next_pc <= decoded_immediate;
                end else begin
                    next_pc <= current_pc + 1;
                end
            end

            if (core_state == 3'b110 && decoded_nzp_write_enable) begin // UPDATE
                nzp <= alu_nzp;
            end
        end
    end
endmodule
