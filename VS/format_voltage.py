import csv

def convert_to_scientific(input_file, output_file):
    with open(input_file, 'r') as f_in, open(output_file, 'w', newline='') as f_out:
        reader = csv.reader(f_in)
        writer = csv.writer(f_out)
        
        # 读取并处理表头
        header = next(reader)
        # 如果需要保留表头，可以写入，或者根据需求调整
        # writer.writerow(header) 
        
        for row in reader:
            if len(row) >= 2:
                try:
                    time_val = float(row[0])
                    voltage_val = float(row[1])
                    # 格式化为科学计数法，保留6位小数为例
                    new_time = f"{time_val:.6e}"
                    new_voltage = f"{voltage_val:.6e}"
                    writer.writerow([new_time, new_voltage])
                except ValueError:
                    continue

if __name__ == "__main__":
    input_path = r"d:\PyRth-1.3.0\VS\processed_voltage.txt"
    output_path = r"d:\PyRth-1.3.0\VS\processed_voltage_scientific.txt"
    convert_to_scientific(input_path, output_path)
    print(f"Conversion complete. Output saved to {output_path}")