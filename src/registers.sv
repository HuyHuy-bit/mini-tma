`default_nettype none
`timescale 1ns/1ns

module registers #(
    parameter THREADS_PER_BLOCK = 4,
    parameter THREAD_ID = 0,
    parameter DATA_BITS = 16
) (
    input wire clk,
    input wire reset,
    input wire enable,

    input reg [DATA_BITS-1:0] block_id,

    input reg [2:0] core_state,

    // Instruction Signals
    input reg [3:0] decoded_rd_address,
    input reg [3:0] decoded_rs_address,
    input reg [3:0] decoded_rt_address,

    // Control Signals
    input reg decoded_reg_write_enable,
    input reg [1:0] decoded_reg_input_mux,
    input reg [7:0] decoded_immediate,

    // Async Global Load Writeback
    input wire lsu_wb_valid,
    input wire [3:0] lsu_wb_rd,

    input reg [DATA_BITS-1:0] alu_out,
    input reg [DATA_BITS-1:0] shared_out,
    input reg [DATA_BITS-1:0] lsu_out,

    output reg [DATA_BITS-1:0] rs,
    output reg [DATA_BITS-1:0] rt
);
    localparam ARITHMETIC = 2'b00,
        MEMORY = 2'b01,
        CONSTANT = 2'b10;

    reg [DATA_BITS-1:0] registers[15:0];

    always @(posedge clk) begin
        if (reset) begin
            rs <= 0;
            rt <= 0;
            for (int r = 0; r < 14; r = r + 1) begin
                registers[r] <= {DATA_BITS{1'b0}};
            end
            registers[14] <= THREADS_PER_BLOCK; // %blockDim
            registers[15] <= THREAD_ID;         // %threadIdx
        end else if (enable) begin
            registers[13] <= block_id;

            if (core_state == 3'b011) begin // REQUEST
                rs <= registers[decoded_rs_address];
                rt <= registers[decoded_rt_address];
            end

            if (core_state == 3'b110 && decoded_reg_write_enable && decoded_rd_address < 13) begin // UPDATE
                case (decoded_reg_input_mux)
                    ARITHMETIC: registers[decoded_rd_address] <= alu_out;
                    MEMORY: registers[decoded_rd_address] <= shared_out;
                    CONSTANT: registers[decoded_rd_address] <= {{(DATA_BITS-8){1'b0}}, decoded_immediate};
                    default: ;
                endcase
            end else if (lsu_wb_valid && lsu_wb_rd < 13) begin
                registers[lsu_wb_rd] <= lsu_out;
            end
        end
    end
endmodule
