import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import os
import shutil
import subprocess
import threading
import queue
import concurrent.futures
from itertools import cycle

import ttkbootstrap as ttk
from ttkbootstrap.constants import *

class AnimatedGifLabel(ttk.Label):
    """一个可以显示动画GIF的标签。"""
    def __init__(self, master, gif_file, *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.frames = []
        self.delay = 100
        self._load_gif(gif_file)
        self.frame_iter = cycle(self.frames)
        self.after_id = None

    def _load_gif(self, gif_file):
        """加载GIF文件的所有帧。"""
        try:
            with Image.open(gif_file) as img:
                self.delay = img.info.get('duration', 100)
                for i in range(img.n_frames):
                    img.seek(i)
                    frame = ImageTk.PhotoImage(img.copy())
                    self.frames.append(frame)
        except FileNotFoundError:
            placeholder = Image.new('RGB', (50, 50), color='grey')
            draw = ImageDraw.Draw(placeholder)
            try:
                font = ImageFont.truetype("msyh.ttc", 12)
            except IOError:
                font = ImageFont.load_default()
            draw.text((10, 15), "No GIF", fill="white", font=font)
            self.frames.append(ImageTk.PhotoImage(placeholder))
        except Exception as e:
            print(f"加载GIF时出错 {gif_file}: {e}")

    def _animate(self):
        """循环播放GIF的帧。"""
        if self.frames: 
            self.config(image=next(self.frame_iter))
            self.after_id = self.after(self.delay, self._animate)

    def start_animation(self):
        """开始播放GIF动画。"""
        if self.frames and not self.after_id:
            self._animate()

    def stop_animation(self):
        """停止播放GIF动画。"""
        if self.after_id:
            self.after_cancel(self.after_id)
            self.after_id = None

# --- LoginPage ---
class LoginPage:
    def __init__(self, root, on_start_callback):
        self.root = root
        self.root.title("欢迎")
        self.root.geometry("1200x600") 
        self.root.resizable(False, False)
        
        self.on_start_callback = on_start_callback
        self.font_name = "Microsoft YaHei"

        self.main_frame = None 
        self._create_widgets()

    def _create_widgets(self):
        self.main_frame = ttk.Frame(self.root, padding=20)
        self.main_frame.pack(expand=True, fill=BOTH)

        # 欢迎标题
        ttk.Label(self.main_frame, text="欢迎使用", font=(self.font_name, 24, "bold"), bootstyle="primary").pack(pady=(50, 20))
        ttk.Label(self.main_frame, text="晶圆图像智能缺陷分析系统", font=(self.font_name, 20, "bold"), bootstyle="info").pack(pady=(0, 50))

        # 系统描述
        ttk.Label(self.main_frame, 
                  text="本系统旨在通过先进的图像处理和机器学习技术，对晶圆图像中的缺陷进行高效、精准的检测与分析。", 
                  font=(self.font_name, 12),
                  wraplength=800,
                  justify="center").pack(pady=(0, 60))

        # 开始诊断按钮
        start_button = ttk.Button(self.main_frame, text="开始诊断 (Start Diagnosis)", 
                                  command=self._start_diagnosis, 
                                  bootstyle="success",
                                  width=30,
                                  cursor="hand2")
        start_button.pack(pady=20)
        start_button.bind("<Return>", lambda event: self._start_diagnosis()) # 允许按回车键启动


    def _start_diagnosis(self):
        if self.main_frame:
            self.main_frame.destroy()
        self.on_start_callback() # 调用回调函数显示主应用窗口

class ImageSearchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("晶圆图像智能缺陷分析系统")
        self.root.geometry("1200x600")

        # --- 实例变量 ---
        self.uploaded_image_path = None
        self.output_image_path = None
        self.result_image_labels = []
        self.result_image_paths = [None] * 10
        self.results_queue = queue.Queue()
        self.font_name = "Microsoft YaHei" 

        # 用于管理右下角不同的视图
        self.results_grid_frame = None
        self.demo_mode_label = None

        # 加载自定义图标
        self.info_icon_image = None
        try:
            icon_img = Image.open("info_icon.png").resize((48, 48))
            self.info_icon_image = ImageTk.PhotoImage(icon_img)
        except FileNotFoundError:
            print("警告: 未找到 'info_icon.png'。自定义对话框将不显示图标。")
        except Exception as e:
            print(f"加载图标时出错: {e}")

        # --- 创建占位图 ---
        self.placeholder_small = self._create_placeholder_image((100, 100), "") # 移除检索结果的占位文字
        self.placeholder_large_upload = self._create_placeholder_image((200, 200), "UPLOAD")
        self.placeholder_large_segment = self._create_placeholder_image((200, 200), "Segmentation")

        # --- 初始化UI ---
        self._create_widgets()
        
        # --- 启动队列处理器 ---
        self.root.after(100, self.process_queue)

    def _create_placeholder_image(self, size, text):
        img = Image.new('RGB', size, color='#4e5d6c')
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("msyh.ttc", 20)
        except IOError:
            font = ImageFont.load_default()
        
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        text_x = (size[0] - text_width) / 2
        text_y = (size[1] - text_height) / 2
        draw.text((text_x, text_y), text, fill='white', font=font)
        return ImageTk.PhotoImage(img)

    def _create_widgets(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=BOTH, expand=YES)

        # 创建一个左侧主框架来容纳上下两个部分
        left_main_frame = ttk.Frame(main_frame)
        left_main_frame.pack(side=LEFT, fill=Y, padx=(0, 10))

        separator = ttk.Separator(main_frame, orient=VERTICAL)
        separator.pack(side=LEFT, fill=Y, padx=5)

        right_main_frame = ttk.Frame(main_frame)
        right_main_frame.pack(side=LEFT, fill=BOTH, expand=YES)
        
        # 将原有的上下框架放入左右主框架中
        top_left_frame = ttk.Frame(left_main_frame)
        top_left_frame.pack(pady=(0, 10), fill=X)

        bottom_left_frame = ttk.Frame(left_main_frame)
        bottom_left_frame.pack(pady=10, fill=X)
        
        top_right_frame = ttk.Frame(right_main_frame)
        top_right_frame.pack(fill=X)
        
        separator_horizontal = ttk.Separator(right_main_frame, orient=HORIZONTAL)
        separator_horizontal.pack(fill=X, pady=20) 

        bottom_right_frame = ttk.Frame(right_main_frame)
        bottom_right_frame.pack(fill=BOTH, expand=YES)

        self._create_top_left_widgets(top_left_frame)
        self._create_top_right_widgets(top_right_frame)
        self._create_bottom_left_widgets(bottom_left_frame)
        self._create_bottom_right_widgets(bottom_right_frame)
        
    def _create_top_left_widgets(self, frame):
        # 使用 pack 布局
        self.upload_label = ttk.Label(frame, image=self.placeholder_large_upload, relief=SOLID, borderwidth=1)
        self.upload_label.pack(pady=5)
        self.upload_label.image = self.placeholder_large_upload
        
        upload_button = ttk.Button(frame, text="上传图片 (Upload)", command=self.upload_and_process_image, bootstyle="primary-outline", width=25)
        upload_button.pack(pady=5)

    def _create_top_right_widgets(self, frame):
        ttk.Label(frame, text="生成描述：", font=(self.font_name, 10, "bold")).pack(anchor="w")
        self.text_var = tk.StringVar(value="等待生成...")
        ttk.Entry(frame, textvariable=self.text_var, state='readonly', font=(self.font_name, 12)).pack(fill=X, pady=(0, 10), ipady=5)

        ttk.Label(frame, text="分类结果：", font=(self.font_name, 10, "bold")).pack(anchor="w")
        self.classification_var = tk.StringVar(value="等待分类...")
        ttk.Entry(frame, textvariable=self.classification_var, state='readonly', font=(self.font_name, 12)).pack(fill=X, pady=(0, 10), ipady=5)
        
        # --- 加载动画 ---
        self.loading_animation = AnimatedGifLabel(frame, "loading.gif") 
        self.loading_animation.pack(pady=5)
        self.loading_animation.pack_forget() 

    def _create_bottom_left_widgets(self, frame):
        self.output_label = ttk.Label(frame, image=self.placeholder_large_segment, relief=SOLID, borderwidth=1)
        self.output_label.pack(pady=5)
        self.output_label.image = self.placeholder_large_segment
        
        download_button = ttk.Button(frame, text="下载分割图 (Download)", command=self.download_output_image, bootstyle="success-outline", width=25)
        download_button.pack(pady=5)

    def _create_bottom_right_widgets(self, frame):
        ttk.Label(frame, text="检索结果：", font=(self.font_name, 12, "bold")).pack(anchor="w")
        
        # 创建用于显示图片网格的框架
        self.results_grid_frame = ttk.Frame(frame)
        self.results_grid_frame.pack(fill=BOTH, expand=YES)

        for i in range(10):
            row, col = i // 5, i % 5
            item_frame = ttk.Frame(self.results_grid_frame, padding=(5, 2, 5, 2)) # (left, top, right, bottom)
            item_frame.grid(row=row, column=col, sticky="nsew")
            
            img_label = ttk.Label(item_frame, image=self.placeholder_small, relief=SOLID, borderwidth=1, cursor="hand2")
            img_label.pack()
            img_label.image = self.placeholder_small
            self.result_image_labels.append(img_label)
            
            img_label.bind("<Button-1>", lambda event, index=i: self._on_result_image_click(index))

        for i in range(5): self.results_grid_frame.grid_columnconfigure(i, weight=1)
        for i in range(2): self.results_grid_frame.grid_rowconfigure(i, weight=0)
        
        # 创建用于显示提示文本的标签（初始时隐藏）
        self.demo_mode_label = ttk.Label(frame, 
                                         text="当前为演示版本，检索功能暂不可用。\n请部署完整数据集以启用此功能。",
                                         font=(self.font_name, 12),
                                         anchor="center",
                                         justify="center",
                                         bootstyle="secondary")
        # 绑定 configure 事件，以便在大小变化时调整 wraplength
        self.demo_mode_label.bind("<Configure>", self._on_demo_label_configure)


    # --- 创建自定义信息对话框 ---
    def show_custom_info_dialog(self, title, message):
        dialog = ttk.Toplevel(title=title)
        dialog.transient(self.root) # 使对话框显示在主窗口之上
        
        main_frame = ttk.Frame(dialog, padding=20)
        main_frame.pack(expand=True, fill=BOTH)

        # 如果图标已加载，则显示图标
        if self.info_icon_image:
            icon_label = ttk.Label(main_frame, image=self.info_icon_image)
            icon_label.pack(side=LEFT, padx=(0, 15))

        # 显示消息文本
        message_label = ttk.Label(main_frame, text=message, wraplength=400, font=(self.font_name, 10))
        message_label.pack(side=LEFT, expand=True, fill=BOTH)

        # 按钮区域
        button_frame = ttk.Frame(dialog, padding=(0, 0, 0, 10))
        button_frame.pack(fill=X)
        ok_button = ttk.Button(button_frame, text="关闭", command=dialog.destroy, bootstyle="primary")
        ok_button.pack()

        # --- 对话框位置和行为 ---
        dialog.update_idletasks()
        # 将对话框居中于主窗口
        root_x = self.root.winfo_x()
        root_y = self.root.winfo_y()
        root_w = self.root.winfo_width()
        root_h = self.root.winfo_height()
        dialog_w = dialog.winfo_width()
        dialog_h = dialog.winfo_height()
        x = root_x + (root_w - dialog_w) // 2
        y = root_y + (root_h - dialog_h) // 2
        dialog.geometry(f"+{x}+{y}")

        dialog.resizable(False, False) # 禁止调整大小
        dialog.grab_set() # 模态化，阻止与其他窗口交互
        ok_button.focus_set() # 将焦点设置在关闭按钮上
        dialog.wait_window() # 等待对话框关闭

    def _on_demo_label_configure(self, event):
        width = event.width if event else self.demo_mode_label.winfo_width()
        self.demo_mode_label.config(wraplength=width - 20)

    def _on_result_image_click(self, index):
        image_path = self.result_image_paths[index]
        if not image_path or not os.path.exists(image_path):
            messagebox.showwarning("提示", "这是一个占位符，没有对应的文件。")
            return

        path_without_ext, _ = os.path.splitext(image_path)
        txt_path = path_without_ext + ".txt"

        if os.path.exists(txt_path):
            try:
                with open(txt_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                self.show_custom_info_dialog(f"内容: {os.path.basename(txt_path)}", content)
            except Exception as e:
                messagebox.showerror("读取错误", f"无法读取文件 {txt_path}:\n{e}")
        else:
            messagebox.showerror("文件未找到", f"未找到对应的文本文件:\n{txt_path}")

    def upload_and_process_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.gif")])
        if not file_path: return

        self.uploaded_image_path = file_path
        img = Image.open(file_path)
        img.thumbnail((200, 200))
        photo = ImageTk.PhotoImage(img)
        self.upload_label.config(image=photo)
        self.upload_label.image = photo

        self._reset_ui_state()
        
        # 开始
        self.loading_animation.pack(pady=5)
        self.loading_animation.start_animation()

        thread = threading.Thread(target=self._run_parallel_processing_thread, args=(file_path,))
        thread.daemon = True
        thread.start()

    def _reset_ui_state(self):
        self.text_var.set("处理中...")
        self.classification_var.set("处理中...")
        self.output_label.config(image=self.placeholder_large_segment)
        self.output_label.image = self.placeholder_large_segment
        self.output_image_path = None
        
        # 重置时，确保图片网格显示，演示模式文本隐藏
        if self.demo_mode_label:
            self.demo_mode_label.pack_forget()
        if self.results_grid_frame:
            self.results_grid_frame.pack(fill=BOTH, expand=YES)

        for i in range(10):
            self.result_image_labels[i].config(image=self.placeholder_small)
            self.result_image_labels[i].image = self.placeholder_small
            self.result_image_paths[i] = None

    def _task_generate_text(self, image_path):
        try:
            script_path = os.path.join('text', 'text_test.py')
            command = ['python', script_path, '--img', image_path]
            result = subprocess.run(command, capture_output=True, text=True, check=True, encoding='utf-8')
            lines = result.stdout.strip().split('\n')
            for i, line in enumerate(lines):
                if "Generated Caption:" in line and i + 1 < len(lines):
                    return lines[i + 1].strip()
            return "未能从脚本获取有效标题"
        except Exception as e:
            return f"文本生成失败: {e}"

    def _task_classify_image(self, image_path):
        try:
            script_path = os.path.join('cla', 'cla_test.py')
            command = ['python', script_path, '--img', image_path]
            result = subprocess.run(command, capture_output=True, text=True, check=True, encoding='utf-8')
            last_line = result.stdout.strip().split('\n')[-1]
            categories = ['hole', 'infilm', 'partical', 'pattern deform', 'scratch']
            class_index = int(last_line)
            return categories[class_index] if 0 <= class_index < len(categories) else "无效索引"
        except Exception as e:
            return f"分类失败: {e}"

    def _task_segment_image(self, image_path):
        try:
            seg_dir = 'seg'
            abs_image_path = os.path.abspath(image_path)
            command = ['python', 'test.py', '--input_image', abs_image_path]
            result = subprocess.run(command, capture_output=True, text=True, check=True, cwd=seg_dir, encoding='utf-8')
            
            output_path = os.path.join(seg_dir, 'result.png')
            if os.path.exists(output_path):
                return output_path
            return "分割图文件未找到"
        except subprocess.CalledProcessError as e:
            error_msg = f"分割脚本执行失败: {e}\nstdout:\n{e.stdout}\nstderr:\n{e.stderr}"
            return error_msg
        except Exception as e:
            return f"分割失败: {e}"

    def _task_retrieve_images(self, image_path):
        try:
            script_path = os.path.join('retri', 'test.py')
            command = ['python', script_path, '--query_img', image_path]
            result = subprocess.run(command, capture_output=True, text=True, check=True, encoding='utf-8')
            
            # 演示模式
            if "DEMO_MODE" in result.stdout:
                return "DEMO_MODE"

            search_results = []
            paths = result.stdout.strip().split('\n')
            for filename in paths:
                if filename.strip():
                    full_path = os.path.join('data', filename.strip())
                    search_results.append((full_path, filename))
            return search_results
        except subprocess.CalledProcessError as e:
            error_details = f"\nstdout:\n{e.stdout}\n\nstderr:\n{e.stderr}"
            return f"检索脚本执行失败: {e}{error_details}"
        except Exception as e:
            return f"检索失败: {e}"

    def _run_parallel_processing_thread(self, image_path):
        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_text = executor.submit(self._task_generate_text, image_path)
            future_class = executor.submit(self._task_classify_image, image_path)
            future_seg = executor.submit(self._task_segment_image, image_path)
            future_retri = executor.submit(self._task_retrieve_images, image_path)

            results['text'] = future_text.result()
            results['class'] = future_class.result()
            results['seg_path'] = future_seg.result()
            results['retri_paths'] = future_retri.result()
        
        self.results_queue.put(results)

    def process_queue(self):
        try:
            results = self.results_queue.get_nowait()
            self.update_ui_with_results(results)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self.process_queue)
            
    def update_ui_with_results(self, results):
        self.loading_animation.stop_animation()
        self.loading_animation.pack_forget()

        # 更新文本描述并检查错误
        text_result = results.get('text', '错误')
        if "失败" in text_result:
            messagebox.showerror("文本生成错误", text_result)
            self.text_var.set("错误")
        else:
            self.text_var.set(text_result)
        
        # 更新分类结果并检查错误
        class_result = results.get('class', '错误')
        if "失败" in class_result:
            messagebox.showerror("分类错误", class_result)
            self.classification_var.set("错误")
        else:
            self.classification_var.set(class_result)
        
        # 更新分割图像并检查错误
        seg_path = results.get('seg_path', '')
        if isinstance(seg_path, str) and os.path.exists(seg_path):
            self.update_output_image(seg_path)
        else:
            messagebox.showerror("分割失败", seg_path)

        # 更新检索结果区域，根据返回结果切换视图
        retri_paths = results.get('retri_paths', [])
        
        if retri_paths == "DEMO_MODE":
            # 如果是演示模式，隐藏图片网格，显示提示文本
            self.results_grid_frame.pack_forget()
            self.demo_mode_label.pack(fill=BOTH, expand=YES, padx=10, pady=10)
            self.root.update_idletasks() 
            self._on_demo_label_configure(None)
        elif isinstance(retri_paths, list):
            # 如果是正常模式，显示图片网格，隐藏提示文本
            self.demo_mode_label.pack_forget()
            self.results_grid_frame.pack(fill=BOTH, expand=YES)
            self.update_search_results(retri_paths)
        else:
            # 如果是其他错误，显示图片网格，并弹窗报错
            self.demo_mode_label.pack_forget()
            self.results_grid_frame.pack(fill=BOTH, expand=YES)
            messagebox.showerror("检索失败", retri_paths)

        print("处理完成，UI已更新。")

    def update_output_image(self, image_path):
        self.output_image_path = image_path
        img = Image.open(image_path)
        img.thumbnail((200, 200))
        photo = ImageTk.PhotoImage(img)
        self.output_label.config(image=photo)
        self.output_label.image = photo

    def update_search_results(self, results):
        num_to_show = min(len(results), 10)
        for i in range(num_to_show):
            image_path, _ = results[i]
            self.result_image_paths[i] = image_path
            if image_path and os.path.exists(image_path):
                try:
                    img = Image.open(image_path)
                    img.thumbnail((100, 100))
                    photo = ImageTk.PhotoImage(img)
                    self.result_image_labels[i].config(image=photo)
                    self.result_image_labels[i].image = photo
                except Exception as e:
                    print(f"加载图片时出错 {image_path}: {e}")
                    self.result_image_labels[i].config(image=self.placeholder_small)
            else:
                self.result_image_labels[i].config(image=self.placeholder_small)

    def download_output_image(self):
        if not self.output_image_path or not os.path.exists(self.output_image_path):
            messagebox.showwarning("无图片", "没有可供下载的分割后图片。")
            return
        save_path = filedialog.asksaveasfilename(
            initialfile=os.path.basename(self.output_image_path),
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )
        if save_path:
            try:
                shutil.copy(self.output_image_path, save_path)
                messagebox.showinfo("成功", f"图片已成功保存到:\n{save_path}")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {e}")

if __name__ == "__main__":
    root = ttk.Window(themename="superhero") # "litera", "superhero", "vapor"

    def show_main_app():
        main_app = ImageSearchApp(root)

    login_page = LoginPage(root, show_main_app)
    
    root.mainloop()



