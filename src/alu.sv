`default_nettype none
`timescale 1ns/1ns

module alu #(
    parameter DATA_BITS = 16
) (
    input wire clk,
    input wire reset,
    input wire enable,

    input reg [2:0] core_state,

    input reg [1:0] decoded_alu_arithmetic_mux,
    input reg decoded_alu_output_mux,

    input reg [DATA_BITS-1:0] rs,
    input reg [DATA_BITS-1:0] rt,
    output wire [DATA_BITS-1:0] alu_out,
    output wire busy
);
    localparam ADD = 2'b00,
        SUB = 2'b01,
        MUL = 2'b10,
        DIV = 2'b11;

    reg [DATA_BITS-1:0] alu_out_reg;
    assign alu_out = alu_out_reg;

    // The register file latches operands in REQUEST, so division loads them on the first WAIT edge.
    localparam DIV_LOAD = DATA_BITS + 1;
    reg [$clog2(DIV_LOAD + 1)-1:0] div_count;
    reg [DATA_BITS-1:0] quotient, remainder, divisor;
    wire [DATA_BITS:0] shifted = {remainder, quotient[DATA_BITS-1]};
    wire [DATA_BITS:0] difference = shifted - {1'b0, divisor};
    assign busy = div_count != 0;

    always @(posedge clk) begin 
        if (reset) begin 
            alu_out_reg <= 0;
            div_count <= 0;
        end else if (enable) begin
            if (core_state == 3'b011 && decoded_alu_arithmetic_mux == DIV) begin // REQUEST
                div_count <= DIV_LOAD;
            end else if (div_count == DIV_LOAD) begin
                quotient <= rs;
                remainder <= 0;
                divisor <= rt;
                div_count <= DATA_BITS;
            end else if (busy) begin
                // A subtraction without a borrow sets the next quotient bit.
                quotient <= {quotient[DATA_BITS-2:0], ~difference[DATA_BITS]};
                remainder <= difference[DATA_BITS] ? shifted[DATA_BITS-1:0] : difference[DATA_BITS-1:0];
                div_count <= div_count - 1;
            end

            if (core_state == 3'b101) begin // EXECUTE
                if (decoded_alu_output_mux == 1) begin 
                    alu_out_reg <= {{(DATA_BITS-3){1'b0}}, (rs - rt > 0), (rs - rt == 0), (rs - rt < 0)};
                end else begin 
                    case (decoded_alu_arithmetic_mux)
                        ADD: begin 
                            alu_out_reg <= rs + rt;
                        end
                        SUB: begin 
                            alu_out_reg <= rs - rt;
                        end
                        MUL: begin 
                            alu_out_reg <= rs * rt;
                        end
                        DIV: begin 
                            alu_out_reg <= quotient;
                        end
                    endcase
                end
            end
        end
    end
endmodule
