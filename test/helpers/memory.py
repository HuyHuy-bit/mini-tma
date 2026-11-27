from typing import List
from .logger import logger


def unpack(signal, width):
    bits = str(signal.value)
    return [int(bits[i : i + width], 2) for i in range(0, len(bits), width)]


def pack(values, width):
    return int("".join(f"{value:0{width}b}" for value in values), 2)


class Memory:
    def __init__(self, dut, addr_bits, data_bits, channels, name):
        self.dut = dut
        self.addr_bits = addr_bits
        self.data_bits = data_bits
        self.memory = [0] * (2**addr_bits)
        self.channels = channels
        self.name = name

        self.mem_read_valid = getattr(dut, f"{name}_mem_read_valid")
        self.mem_read_address = getattr(dut, f"{name}_mem_read_address")
        self.mem_read_ready = getattr(dut, f"{name}_mem_read_ready")
        self.mem_read_data = getattr(dut, f"{name}_mem_read_data")

        if name != "program":
            self.mem_write_valid = getattr(dut, f"{name}_mem_write_valid")
            self.mem_write_address = getattr(dut, f"{name}_mem_write_address")
            self.mem_write_data = getattr(dut, f"{name}_mem_write_data")
            self.mem_write_ready = getattr(dut, f"{name}_mem_write_ready")

    def run(self):
        read_valid = unpack(self.mem_read_valid, 1)[: self.channels]
        read_address = unpack(self.mem_read_address, self.addr_bits)
        read_data = [
            self.memory[address] if valid else 0 for valid, address in zip(read_valid, read_address)
        ]
        self.mem_read_data.value = pack(read_data, self.data_bits)
        self.mem_read_ready.value = pack(read_valid, 1)

        if self.name == "program":
            return

        write_valid = unpack(self.mem_write_valid, 1)[: self.channels]
        write_address = unpack(self.mem_write_address, self.addr_bits)
        write_data = unpack(self.mem_write_data, self.data_bits)
        for valid, address, data in zip(write_valid, write_address, write_data):
            if valid:
                self.memory[address] = data
        self.mem_write_ready.value = pack(write_valid, 1)

    def write(self, address, data):
        if address < len(self.memory):
            self.memory[address] = data

    def load(self, rows: List[int]):
        for address, data in enumerate(rows):
            self.write(address, data)

    def display(self, rows, decimal=True):
        logger.info("\n")
        logger.info(f"{self.name.upper()} MEMORY")

        table_size = (8 * 2) + 3
        logger.info("+" + "-" * (table_size - 3) + "+")

        header = "| Addr | Data "
        logger.info(header + " " * (table_size - len(header) - 1) + "|")

        logger.info("+" + "-" * (table_size - 3) + "+")
        for i, data in enumerate(self.memory):
            if i < rows:
                if decimal:
                    row = f"| {i:<4} | {data:<4}"
                    logger.info(row + " " * (table_size - len(row) - 1) + "|")
                else:
                    data_bin = format(data, f"0{16}b")
                    row = f"| {i:<4} | {data_bin} |"
                    logger.info(row + " " * (table_size - len(row) - 1) + "|")
        logger.info("+" + "-" * (table_size - 3) + "+")
