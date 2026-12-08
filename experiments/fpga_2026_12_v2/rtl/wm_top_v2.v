`timescale 1ns/1ps
`default_nettype none
// Thin pin wrapper for Yosys Xilinx UltraScale+ (VU47P) synthesis.
module wm_top_v2 #(
    parameter integer L = 16,
    parameter integer EW_L = 2,
    parameter integer W = 8,
    parameter integer MAW = 11,
    parameter integer C = 1,
    parameter integer MANTISSA_SCALE = 1,
    parameter integer DUAL_MAC = 0,
    parameter integer A_MV = 16) (
    input  wire clk, input wire rst, input wire start, output wire done, output wire busy,
    input  wire [31:0] w_chunk, input wire w_v, output wire w_r,
    input  wire [31:0] d_chunk, input wire d_v, output wire d_r,
    output wire [31:0] o_chunk, output wire o_v, input wire o_r);

    localparam WW = L * W, DW = L * 16;
    reg [WW-1:0] w_sr; reg [DW-1:0] d_sr;
    wire [DW-1:0] o_word;
    always @(posedge clk) begin
        if (w_v) w_sr <= {w_sr[WW-33:0], w_chunk};
        if (d_v) d_sr <= {d_sr[DW-33:0], d_chunk};
    end
    assign o_chunk = o_word[31:0];

    wire [47:0] cyc, mac; wire [9:0] pc; wire op_done, en;
    wm_engine_v2 #(
        .L(L), .EW_L(EW_L), .W(W), .MAW(MAW), .C(C),
        .MANTISSA_SCALE(MANTISSA_SCALE), .DUAL_MAC(DUAL_MAC), .A_MV(A_MV)
    ) dut (
        .clk(clk), .rst(rst), .start(start), .done(done), .busy(busy),
        .w_data(w_sr), .w_valid(w_v), .w_ready(w_r),
        .d_data(d_sr), .d_valid(d_v), .d_ready(d_r),
        .o_data(o_word), .o_valid(o_v), .o_ready(o_r),
        .cyc_active(cyc), .mac_count(mac), .pc(pc), .op_done(op_done), .en(en));
endmodule
`default_nettype wire
