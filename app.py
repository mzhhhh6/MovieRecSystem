from flask import Flask, render_template, jsonify, request, session
from flask_cors import CORS
import pymysql

app = Flask(__name__)
CORS(app)
app.secret_key = 'movie_recommend_2026_secure_key'

db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '123',
    'database': 'movie_recommend',
    'cursorclass': pymysql.cursors.DictCursor,
    'charset': 'utf8mb4'
}
db = pymysql.connect(**db_config)

# ------------------- 首页 -------------------
@app.route('/')
def index():
    return render_template('index.html')

# ------------------- 登录 -------------------
@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    user_id = data.get('user_id')
    password = data.get('password')
    with db.cursor() as cursor:
        cursor.execute("SELECT * FROM user WHERE user_id=%s AND password=%s",(user_id,password))
        u = cursor.fetchone()
    if not u:
        return jsonify({"code":401,"message":"账号或密码错误"})
    session['user_id']=user_id
    return jsonify({"code":200,"message":"成功","data":{"user_id":user_id,"favorite_genres":u['favorite_genre'].split(',')}})

# ------------------- 注册 -------------------
@app.route('/api/register', methods=['POST'])
def register():
    data = request.get_json()
    uid = data.get('user_id')
    pwd = data.get('password')
    fav = ','.join(data.get('favorite_genres',[]))
    with db.cursor() as c:
        c.execute("INSERT INTO user(user_id,password,favorite_genre)VALUES(%s,%s,%s)",(uid,pwd,fav))
        db.commit()
    return jsonify({"code":200,"message":"注册成功"})

# ------------------- 退出 -------------------
@app.route('/api/logout',methods=['POST'])
def logout():
    session.clear()
    return jsonify({"code":200,"message":"退出成功"})

# ------------------- 电影相关 -------------------
@app.route('/api/recommend')
def recommend():
    uid=session.get('user_id')
    if not uid:return jsonify({"code":401,"data":[]})
    with db.cursor() as c:
        c.execute("SELECT favorite_genre FROM user WHERE user_id=%s",(uid,))
        g = c.fetchone()['favorite_genre']
        gs = [f"%{i}%" for i in g.split(',')]
        sql="SELECT * FROM movie WHERE genre LIKE %s" + " OR genre LIKE %s"*(len(gs)-1) + " ORDER BY rating DESC LIMIT 8"
        c.execute(sql,gs)
        return jsonify({"code":200,"data":c.fetchall()})

@app.route('/api/search')
def search():
    q = request.args.get('query')
    with db.cursor() as c:
        c.execute("SELECT * FROM movie WHERE title LIKE %s OR genre LIKE %s",(f"%{q}%",f"%{q}%"))
        return jsonify({"code":200,"data":c.fetchall()})

@app.route('/api/all')
def allmovie():
    with db.cursor() as c:
        c.execute("SELECT * FROM movie ORDER BY rating DESC")
        return jsonify({"code":200,"data":c.fetchall()})

@app.route('/detail/<int:movie_id>')
def detail(movie_id):
    uid=session.get('user_id')
    if not uid:return "<script>alert('请登录');location.href='/'</script>"
    try:
        with db.cursor() as cursor:
            cursor.execute("SELECT * FROM movie WHERE movie_id=%s",(movie_id,))
            m = cursor.fetchone()
            cursor.execute("SELECT rating FROM movie_rating WHERE user_id=%s AND movie_id=%s",(uid,movie_id))
            my_rating = cursor.fetchone()
            cursor.execute("SELECT user_id,content,create_time FROM movie_comment WHERE movie_id=%s ORDER BY create_time DESC",(movie_id,))
            comments = cursor.fetchall()
        return render_template('detail.html', movie=m, my_rating=my_rating, comments=comments)
    except:
        return "<script>alert('加载失败');history.back();</script>"

@app.route('/api/submit-rating',methods=['POST'])
def rate():
    uid=session.get('user_id')
    d=request.get_json()
    with db.cursor() as c:
        c.execute("REPLACE INTO movie_rating(user_id,movie_id,rating)VALUES(%s,%s,%s)",(uid,d['movie_id'],d['rating']))
        db.commit()
    return jsonify({"code":200,"message":"评分成功"})

@app.route('/api/submit-comment',methods=['POST'])
def submit_comment():
    uid=session.get('user_id')
    d=request.get_json()
    with db.cursor() as c:
        c.execute("INSERT INTO movie_comment(user_id,movie_id,content)VALUES(%s,%s,%s)",
                  (uid,d['movie_id'],d['content']))
        db.commit()
    return jsonify({"code":200,"message":"评论成功"})

# ==================== 个人中心 ====================
@app.route('/profile')
def profile():
    if not session.get('user_id'):return "<script>alert('请登录');location.href='/'</script>"
    return render_template('profile.html')

@app.route('/api/profile/info')
def profile_info():
    uid=session.get('user_id')
    with db.cursor() as c:
        c.execute("SELECT user_id,favorite_genre FROM user WHERE user_id=%s",(uid,))
        return jsonify(c.fetchone())

@app.route('/api/profile/comment')
def profile_comment():
    uid=session.get('user_id')
    with db.cursor() as c:
        c.execute("""
            SELECT m.title, c.content, c.create_time
            FROM movie_comment c
            JOIN movie m ON c.movie_id = m.movie_id
            WHERE c.user_id=%s
            ORDER BY c.id DESC
        """,(uid,))
        return jsonify(c.fetchall())

@app.route('/api/profile/update-pwd',methods=['POST'])
def update_pwd():
    uid=session.get('user_id')
    d=request.get_json()
    old=d['old_pwd']
    new=d['new_pwd']
    with db.cursor() as c:
        c.execute("SELECT * FROM user WHERE user_id=%s AND password=%s",(uid,old))
        if not c.fetchone():
            return jsonify({"message":"原密码错误"})
        c.execute("UPDATE user SET password=%s WHERE user_id=%s",(new,uid))
        db.commit()
    return jsonify({"message":"修改成功"})

if __name__ == '__main__':
    app.run(debug=True,host='0.0.0.0',port=5000)