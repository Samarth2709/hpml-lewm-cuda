// Thin pin wrapper for place and route: narrow stream pins, counters readable through a byte port.
`default_nettype none
module wm_top #(parameter integer L = 16, parameter integer W = 8, parameter integer MAW = 10,
                parameter PROG = "prog.hex", parameter TABLE = "act_table.hex") (
    input wire clk, input wire rst_n, input wire start, output wire done,
    input wire [31:0] w_in, input wire w_in_valid, output wire w_in_ready,
    input wire [15:0] d_in, input wire d_in_valid, output wire d_in_ready,
    output wire [15:0] o_out, output wire o_out_valid, input wire o_out_ready,
    input wire [3:0] stat_sel, output reg [7:0] stat);
    localparam WCH = (L*W + 31) / 32;
    reg rst;
    always @(posedge clk) rst <= !rst_n;
    reg [WCH*32-1:0] wbuf; reg [7:0] wcnt; wire wfull = wcnt == WCH; wire w_ready;
    reg [L*16-1:0] dbuf; reg [7:0] dcnt; wire dfull = dcnt == L; wire d_ready;
    reg [L*16-1:0] obuf; reg [7:0] ocnt; wire o_valid; wire [L*16-1:0] o_data;
    wire [47:0] cyc, mac; wire [9:0] pc; wire busy, op_done, en;
    assign w_in_ready = !wfull; assign d_in_ready = !dfull;
    assign o_out = obuf[15:0]; assign o_out_valid = ocnt != 0;
    always @(posedge clk) begin
        if (rst) begin wcnt <= 0; dcnt <= 0; ocnt <= 0; end
        else begin
            if (w_in_valid && !wfull) begin wbuf <= {w_in, wbuf[WCH*32-1:32]}; wcnt <= wcnt + 8'd1; end
            else if (wfull && w_ready) wcnt <= 0;
            if (d_in_valid && !dfull) begin dbuf <= {d_in, dbuf[L*16-1:16]}; dcnt <= dcnt + 8'd1; end
            else if (dfull && d_ready) dcnt <= 0;
            if (ocnt == 0 && o_valid) begin obuf <= o_data; ocnt <= L; end
            else if (ocnt != 0 && o_out_ready) begin obuf <= {16'd0, obuf[L*16-1:16]}; ocnt <= ocnt - 8'd1; end
        end
        case (stat_sel)
            4'd0: stat <= cyc[7:0];   4'd1: stat <= cyc[15:8];  4'd2: stat <= cyc[23:16]; 4'd3: stat <= cyc[31:24];
            4'd4: stat <= cyc[39:32]; 4'd5: stat <= cyc[47:40]; 4'd6: stat <= mac[7:0];   4'd7: stat <= mac[15:8];
            4'd8: stat <= mac[23:16]; 4'd9: stat <= mac[31:24]; 4'd10: stat <= mac[39:32]; 4'd11: stat <= mac[47:40];
            4'd12: stat <= pc[7:0];   4'd13: stat <= {busy, op_done, en, 3'd0, pc[9:8]};
            default: stat <= 8'd0;
        endcase
    end
    wm_engine #(.L(L), .W(W), .MAW(MAW), .PROG(PROG), .TABLE(TABLE)) u_engine (
        .clk(clk), .rst(rst), .start(start), .done(done), .busy(busy),
        .w_data(wbuf[L*W-1:0]), .w_valid(wfull), .w_ready(w_ready),
        .d_data(dbuf), .d_valid(dfull), .d_ready(d_ready),
        .o_data(o_data), .o_valid(o_valid), .o_ready(ocnt == 0),
        .cyc_active(cyc), .mac_count(mac), .pc(pc), .op_done(op_done), .en(en));
endmodule
`default_nettype wire
