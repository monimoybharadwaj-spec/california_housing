import sys

def error_message_detail(error : Exception, error_detail : sys):

    _, _, exec_tb = error_detail.exc_info()
    
    if exec_tb is None:
        return f"Error : {str(error)}"
    
    file_name = exec_tb.tb_frame.f_code.co_filename
    line_number = exec_tb.tb_lineno

    error_message = (
        f"Error occured in script : [{file_name}] at line number : [{line_number}] "
        f"Error message : {str(error)}"
    )
    return error_message

class CustomException(Exception):

    def __init__(self, error_message : Exception, error_detail : sys):
        super().__init__(error_message)

        self.error_message = error_message_detail(error_message, error_detail)

    def __str__(self):
        return self.error_message