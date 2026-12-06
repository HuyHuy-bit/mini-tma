`default_nettype none
`timescale 1ns/1ns

// Hold a global-memory request until the controller asserts ready.
module lsu #(
    parameter ADDR_BITS = 16,
    parameter DATA_BITS = 16
) (
    input wire clk,
    input wire reset,
    input wire enable,

    input wire start_read,
    input wire start_write,
    input wire clear_done,

    input reg [DATA_BITS-1:0] rs,
    input reg [DATA_BITS-1:0] rt,

    // Data Memory
    output wire mem_read_valid,
    output wire [ADDR_BITS-1:0] mem_read_address,
    input reg mem_read_ready,
    input reg [DATA_BITS-1:0] mem_read_data,
    output wire mem_write_valid,
    output wire [ADDR_BITS-1:0] mem_write_address,
    output wire [DATA_BITS-1:0] mem_write_data,
    input reg mem_write_ready,

    output reg [1:0] lsu_state,
    output reg [DATA_BITS-1:0] lsu_out
);
    localparam IDLE = 2'b00, REQUESTING = 2'b01, WAITING = 2'b10, DONE = 2'b11;

    reg read_valid, write_valid, is_write;
    reg [ADDR_BITS-1:0] address;
    reg [DATA_BITS-1:0] write_data;

    assign mem_read_valid = read_valid;
    assign mem_write_valid = write_valid;
    assign mem_read_address = address;
    assign mem_write_address = address;
    assign mem_write_data = write_data;

    always @(posedge clk) begin
        if (reset) begin
            lsu_state <= IDLE;
            lsu_out <= 0;
            read_valid <= 0;
            write_valid <= 0;
            address <= 0;
            write_data <= 0;
            is_write <= 0;
        end else if (enable) begin
            case (lsu_state)
                IDLE: begin
                    if (start_read || start_write) begin
                        lsu_state <= REQUESTING;
                        is_write <= start_write;
                    end
                end
                REQUESTING: begin
                    address <= rs;
                    if (is_write) begin
                        write_valid <= 1'b1;
                        write_data <= rt;
                    end else begin
                        read_valid <= 1'b1;
                    end
                    lsu_state <= WAITING;
                end
                WAITING: begin
                    if (is_write) begin
                        if (mem_write_ready) begin
                            write_valid <= 1'b0;
                            lsu_state <= DONE;
                        end
                    end else if (mem_read_ready) begin
                        read_valid <= 1'b0;
                        lsu_out <= mem_read_data;
                        lsu_state <= DONE;
                    end
                end
                DONE: begin
                    if (clear_done) begin
                        lsu_state <= IDLE;
                    end
                end
            endcase
        end
    end
endmodule
