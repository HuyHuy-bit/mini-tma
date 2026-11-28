`default_nettype none
`timescale 1ns/1ns

module dcr #(
    parameter DATA_BITS = 16
) (
    input wire clk,
    input wire reset,

    input wire device_control_write_enable,
    input wire [DATA_BITS-1:0] device_control_data,
    output wire [DATA_BITS-1:0] thread_count
);
    reg [DATA_BITS-1:0] device_conrol_register;
    assign thread_count = device_conrol_register;

    always @(posedge clk) begin
        if (reset) begin
            device_conrol_register <= 0;
        end else begin
            if (device_control_write_enable) begin 
                device_conrol_register <= device_control_data;
            end
        end
    end
endmodule
